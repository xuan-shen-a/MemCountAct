"""Optional, passive capture of policy inputs, actions and memory indices.

This module never calls the policy a second time and never evaluates task
conditions (some RLBench conditions latch when queried). Simulator metadata is
saved separately for annotation, and is never inserted into policy inputs.
"""

import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _json_write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def _memory_state(agent):
    network = agent._network
    network = getattr(network, "module", network)
    result = {}
    for name in ("mvt1", "mvt2"):
        module = getattr(network, name, None)
        if module is None:
            continue
        banks = getattr(module, "memory_bank_multiview", [])
        current = int(getattr(module, "curr_obs_idx", 0))
        # Matches the current reader in mvt_sam2_single.py. Fine branch does
        # not execute that reader, even if its use_memory attribute is true.
        active = bool(getattr(module, "use_memory", False) and getattr(module, "no_feat", False))
        capacity = int(getattr(module, "num_maskmem", 0))
        result[name] = {
            "memory_active": active,
            "current_index": current,
            "capacity": capacity,
            "resident_by_view": [sorted(int(k) for k in bank) for bank in banks],
            "read_by_view": [
                [current - age for age in range(1, min(len(bank), capacity) + 1)]
                if active else [] for bank in banks
            ],
            "reader_definition": "current reader: current_index-age; age=1..min(size,capacity)",
        }
    return result


def _scoring_state(env):
    """Read-only simulation context, not an observation provided to policy."""
    task_env = env._task
    task = task_env._task
    robot = task.robot
    result = {
        "annotation_only_not_policy_input": True,
        "variation_number": int(task_env._variation_number),
        "language": env._lang_goal,
        "ee_tip_pose_xyzw": robot.arm.get_tip().get_pose(),
        "arm_joint_positions": robot.arm.get_joint_positions(),
        "objects": {},
    }
    for attr in ("stage", "press_count", "required_presses", "target_index",
                 "button_displacement", "_left_origin", "_center_reached",
                 "_returned_after_presses"):
        if hasattr(task, attr):
            result[attr] = getattr(task, attr)
    if hasattr(task, "required_presses"):
        result["block_detected_by_targets"] = [
            bool(sensor.is_detected(task._block)) for sensor in task._detectors]
        result["grasped_object_names"] = [
            obj.get_name() for obj in robot.gripper.get_grasped_objects()]
    for attr in ("_block", "_patch_block", "_center_block", "_button", "button"):
        obj = getattr(task, attr, None)
        if obj is not None:
            result["objects"][attr] = {"name": obj.get_name(), "position": obj.get_position()}
    for attr in ("_targets", "drawer_parts"):
        objects = getattr(task, attr, None)
        if objects is not None:
            result["objects"][attr] = [
                {"name": obj.get_name(), "position": obj.get_position()} for obj in objects
            ]
    for attr in ("_button_joint", "button_joint"):
        joint = getattr(task, attr, None)
        if joint is not None:
            result[attr] = float(joint.get_joint_position())
    if hasattr(task, "drawer_joints"):
        result["drawer_joint_positions"] = [float(j.get_joint_position()) for j in task.drawer_joints]
    return result


def _save_views(folder, arrays, decision_t):
    cameras = sorted(k[:-4] for k in arrays if k.endswith("_rgb"))
    preview = Image.new("RGB", (1024, max(1, (len(cameras) + 1) // 2) * 282), "#101820")
    draw = ImageDraw.Draw(preview)
    for index, camera in enumerate(cameras):
        row, col = divmod(index, 2)
        x, y = col * 512, row * 282
        rgb = arrays[camera + "_rgb"]
        if rgb.shape[0] == 3:
            rgb = rgb.transpose(1, 2, 0)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        Image.fromarray(rgb).save(folder / (camera + "_rgb.png"))
        preview.paste(Image.fromarray(rgb).resize((256, 256)), (x, y + 26))
        draw.text((x + 8, y + 6), f"t={decision_t} | {camera} | RGB", fill="white")
        cloud = arrays.get(camera + "_point_cloud")
        extrinsic = arrays.get(camera + "_camera_extrinsics")
        if cloud is not None and extrinsic is not None:
            if cloud.shape[0] == 3:
                cloud = cloud.transpose(1, 2, 0)
            # Camera-to-world extrinsic; recover optical camera z in meters.
            camera_points = (cloud - extrinsic[:3, 3]) @ extrinsic[:3, :3]
            depth = camera_points[:, :, 2].astype(np.float32)
            np.save(folder / (camera + "_camera_z_m.npy"), depth)
            gray = (np.nan_to_num(depth, nan=0).clip(0, 2) / 2 * 255).astype(np.uint8)
            depth_img = Image.fromarray(gray).convert("RGB")
            depth_img.save(folder / (camera + "_depth_preview.png"))
            preview.paste(depth_img.resize((256, 256)), (x + 256, y + 26))
            draw.text((x + 260, y + 6), "pointcloud depth | 0..2m", fill="white")
    preview.save(folder / "overview.jpg", quality=92)


class DecisionTrace:
    def __init__(self, root, task, episode, env):
        self.folder = Path(root) / task / f"episode_{episode:04d}"
        self.folder.mkdir(parents=True, exist_ok=False)
        self.task = task
        self.episode = episode
        self.env = env
        self.rows = []
        self.pending = None
        self.t = 0
        self.dense_motion = None

    def wrap(self, agent):
        trace = self

        class TracedAgent:
            def __getattr__(self, name):
                return getattr(agent, name)

            def act(self, *args, **kwargs):
                observation = args[1] if len(args) > 1 else kwargs["observation"]
                return trace.act(agent, observation, args, kwargs)

        return TracedAgent()

    def act(self, agent, observation, args, kwargs):
        if self.pending is not None:
            raise RuntimeError("Unexpected additional policy call without a transition")
        folder = self.folder / f"step_{self.t:03d}"
        folder.mkdir()
        arrays = {k: v.detach().cpu().numpy()[0, 0].copy() for k, v in observation.items()}
        np.savez_compressed(folder / "policy_input.npz", **arrays)
        _save_views(folder, arrays, self.t)
        row = {
            "t": self.t,
            "observation_is_pre_action": True,
            "policy_input_file": f"step_{self.t:03d}/policy_input.npz",
            "low_dim_state": arrays.get("low_dim_state", np.array([])).tolist(),
            "memory_before": _memory_state(agent),
            "scoring_state": _scoring_state(self.env),
            "input_shapes": {k: list(v.shape) for k, v in arrays.items()},
        }
        _json_write(folder / "decision.json", row)
        try:
            act_result = agent.act(*args, **kwargs)
        except Exception as exc:
            row["policy_error"] = repr(exc)
            _json_write(folder / "decision.json", row)
            raise
        action = np.asarray(act_result.action).tolist()
        row["action"] = action
        if hasattr(agent, "_last_action_debug"):
            row["policy_debug"] = agent._last_action_debug
        row["action_schema"] = "x,y,z,qx,qy,qz,qw,gripper_open,ignore_collisions"
        row["memory_after"] = _memory_state(agent)
        _json_write(folder / "decision.json", row)
        self.pending = row
        if os.environ.get('SAM2ACT_DENSE_TRACE') == '1':
            if self.dense_motion is None:
                from .dense_motion_trace import DenseMotionTrace
                self.dense_motion = DenseMotionTrace(self.folder, self.env)
            self.dense_motion.begin(self.t, act_result.action)
        return act_result

    def transition(self, transition):
        if self.pending is None:
            raise RuntimeError("Transition without a traced policy call")
        row = self.pending
        if self.dense_motion is not None:
            self.dense_motion.end()
        row.update(reward=float(transition.reward), terminal=bool(transition.terminal),
                   timeout=bool(transition.timeout))
        row["post_transition_scoring_state"] = _scoring_state(self.env)
        _json_write(self.folder / f"step_{self.t:03d}" / "decision.json", row)
        with (self.folder / "decisions.jsonl").open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
        self.rows.append(row)
        self.pending = None
        self.t += 1
        if transition.terminal:
            # Terminal o_T is useful context, but never a decision/query frame.
            final = transition.final_observation
            if final is not None:
                np.savez_compressed(self.folder / "terminal_observation.npz", **final)

    def finish(self, error=None):
        if self.dense_motion is not None:
            self.dense_motion.close()
        _json_write(self.folder / "episode.json", {
            "task": self.task, "episode": self.episode, "decisions": len(self.rows),
            "complete": bool(self.rows and self.rows[-1]["terminal"] and error is None),
            "success": bool(self.rows and self.rows[-1]["reward"] > 99 and error is None),
            "error": None if error is None else repr(error),
            "note": "All step images precede their action; terminal observation has no decision index.",
        })
        fields = ["task", "episode", "t", "stage", "cue_visible", "cue_end", "query", "notes"]
        with (self.folder / "annotations_template.csv").open("w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(fp, fieldnames=fields)
            writer.writeheader()
            writer.writerows(dict(task=self.task, episode=self.episode, t=row["t"],
                                  stage="", cue_visible="unlabeled", cue_end=0, query=0, notes="")
                             for row in self.rows)
        _write_annotation_page(self.folder, self.task, self.episode, self.rows)
        _write_index(self.folder.parent.parent)


def _write_index(root):
    import html
    links = []
    for path in sorted(root.glob("*/episode_*/episode.json")):
        metadata = json.loads(path.read_text())
        href = path.parent.relative_to(root).as_posix() + "/annotate.html"
        label = f"{metadata['task']} / episode {metadata['episode']} / {metadata['decisions']} decisions / success={metadata['success']}"
        links.append(f'<li><a href="{html.escape(href)}">{html.escape(label)}</a></li>')
    (root / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Decision traces</title>'
        '<body style="font:18px sans-serif;max-width:1100px;margin:40px auto"><h1>决策观测标注</h1>'
        '<p>点击一个回合。所有图片均为动作执行前的观测，t 从 0 开始。标注后下载 JSON 保存。</p><ul>'
        + "".join(links) + '</ul></body>', encoding="utf-8")


def _write_annotation_page(folder, task, episode, rows):
    # Embed metadata so this works directly from a local file, without fetch/server.
    import html
    data = json.dumps([{
        "t": r["t"], "action": r["action"], "memory": r["memory_before"],
        "state": r["scoring_state"], "low_dim_state": r["low_dim_state"],
    } for r in rows], ensure_ascii=False, default=_json_default).replace("<", "\\u003c")
    page = _ANNOTATION_HTML.replace("__TASK__", html.escape(task)).replace("__EPISODE__", str(episode))
    page = page.replace("__DATA__", data).replace("__TASK_JSON__", json.dumps(task))
    draft_path = folder / "annotations_draft.json"
    initial_labels = None
    if draft_path.exists():
        draft = json.loads(draft_path.read_text(encoding="utf-8"))
        if draft["task"] != task or draft["episode"] != episode or [r["t"] for r in draft["rows"]] != [r["t"] for r in rows]:
            raise ValueError(f"Mismatched draft annotations: {draft_path}")
        initial_labels = draft["rows"]
    page = page.replace("__INITIAL_LABELS__", json.dumps(initial_labels, ensure_ascii=False).replace("<", "\\u003c"))
    (folder / "annotate.html").write_text(page, encoding="utf-8")


_ANNOTATION_HTML = r'''<!doctype html><html lang="zh"><meta charset="utf-8">
<title>__TASK__ episode __EPISODE__ 标注</title>
<style>body{font:16px system-ui;margin:24px auto;max-width:1200px;background:#f6f7fa;color:#172134}header{position:sticky;top:0;background:white;padding:12px;border:1px solid #ccc;z-index:2}button,select,input{padding:7px;margin:4px}article{background:white;margin:20px 0;padding:16px;border:1px solid #ccc}img{width:100%;height:auto}pre{white-space:pre-wrap;font-size:13px}textarea{width:95%;height:50px}#status{font-weight:bold;color:#8b3d00}</style>
<header><b>__TASK__ / episode __EPISODE__</b><br>
<button onclick="saveFile('json')">下载标注 JSON</button><button onclick="saveFile('csv')">下载标注 CSV</button>
<label>导入标注 JSON <input type="file" accept=".json" onchange="importFile(this)"></label><div id="status"></div></header>
<p>每张图是预测 a_t 之前的 o_t。RGB 与由输入点云还原的深度一起看；原始输入位于 step_NNN/policy_input.npz。
先填写所有相关时刻的阶段和线索可见性，再各选一个 cue_end、query。query 是首次必须依据历史区分目标的动作，不能仅按预测是否出错选择。
无法确认请选择 uncertain，不要强行给出 D。页面会尝试本地保存，关闭前仍须下载备份。</p>
<p>cue_end 需要是 query 之前最后一个含线索的观测；其后至 query 的全部观测应标 absent。
query 之后的线索字段标 not_applicable，不据机器人已选的位置倒推原目标。
这只能通过格式与顺序校验，仍需跨目标对照排查残留姿态/点云等线索。</p><main id="main"></main>
<script>
const task=__TASK_JSON__, episode=__EPISODE__, frames=__DATA__;
const storageKey='sam2act-annotation:'+location.pathname;
let labels=__INITIAL_LABELS__ || frames.map(r=>({task,episode,t:r.t,stage:'',cue_visible:'unlabeled',cue_end:0,query:0,notes:''}));
try{const old=JSON.parse(localStorage.getItem(storageKey));if(old&&old.length===labels.length)labels=old;}catch(e){}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function render(){document.getElementById('main').innerHTML=frames.map((r,i)=>`<article id="t${r.t}"><h2>t=${r.t}</h2>
<img loading="lazy" src="step_${String(r.t).padStart(3,'0')}/overview.jpg">
<pre>动作 a_${r.t} [xyz / quaternion xyzw / gripper / collision]: ${esc(JSON.stringify(r.action))}\n历史读取（新→旧）: ${esc(JSON.stringify(r.memory.mvt1?.read_by_view?.[0]||[]))}\n实际低维输入: ${esc(JSON.stringify(r.low_dim_state))}</pre>
<label>阶段 <input value="${esc(labels[i].stage)}" placeholder="如 center_grasp / return_select" onchange="update(${i},'stage',this.value)"></label>
<label>当前输入含目标线索 <select onchange="update(${i},'cue_visible',this.value)">${['unlabeled','present','absent','uncertain','not_applicable'].map(v=>`<option ${labels[i].cue_visible===v?'selected':''}>${v}</option>`).join('')}</select></label>
<label><input type="radio" name="cue_end" ${labels[i].cue_end?'checked':''} onchange="mark(${i},'cue_end')">最后线索 cue_end</label>
<label><input type="radio" name="query" ${labels[i].query?'checked':''} onchange="mark(${i},'query')">首次回忆决策 query</label>
<textarea placeholder="标注依据/疑点" onchange="update(${i},'notes',this.value)">${esc(labels[i].notes)}</textarea>
<details><summary>评分侧场景状态（没有输入模型；不能据此认定画面可见）</summary><pre>${esc(JSON.stringify(r.state,null,2))}</pre></details>
</article>`).join('');validate();}
function persist(){try{localStorage.setItem(storageKey,JSON.stringify(labels));}catch(e){}validate();}
function update(i,k,v){labels[i][k]=v;persist();}
function mark(i,k){labels.forEach((r,j)=>r[k]=Number(i===j));persist();}
function validate(){const c=labels.filter(r=>r.cue_end),q=labels.filter(r=>r.query);let msg='未完成：各选择一个 cue_end 和 query。';
if(c.length===1&&q.length===1){const ct=c[0].t,qt=q[0].t;const between=labels.filter(r=>r.t>ct&&r.t<=qt);const issues=[];
if(qt<=ct)issues.push('query 必须晚于 cue');if(c[0].cue_visible!=='present')issues.push('cue 必须标 present');
if(labels.some(r=>r.t<=qt&&r.cue_visible==='not_applicable'))issues.push('query及之前不能标not_applicable');
const pending=between.filter(r=>r.cue_visible!=='absent');if(pending.length)issues.push('t='+pending.map(r=>r.t).join(',')+' 的线索尚未确认为 absent');
msg=`候选 D=${qt-ct}（cue=${ct}, query=${qt}）。`+(issues.length?'待复核：'+issues.join('；'):'顺序/可见性填写通过；仍需人工复核输入泄露与 query 语义。');}
document.getElementById('status').textContent=msg;}
function download(text,name,type){const u=URL.createObjectURL(new Blob([text],{type}));const a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}
function saveFile(kind){const name=`${task}_episode_${String(episode).padStart(4,'0')}_annotations`;
if(kind==='json')download(JSON.stringify({schema_version:1,task,episode,rows:labels},null,2),name+'.json','application/json');
else{const keys=['task','episode','t','stage','cue_visible','cue_end','query','notes'];const quote=x=>'"'+String(x??'').replace(/"/g,'""')+'"';download('\ufeff'+[keys.map(quote).join(','),...labels.map(r=>keys.map(k=>quote(r[k])).join(','))].join('\n'),name+'.csv','text/csv');}}
async function importFile(input){try{const d=JSON.parse(await input.files[0].text());if(d.task!==task||d.episode!==episode||d.rows.length!==frames.length||d.rows.some((r,i)=>r.t!==frames[i].t))throw Error('任务、回合或时刻不匹配');labels=d.rows;persist();render();}catch(e){alert(e.message);}}
render();
</script></html>'''
