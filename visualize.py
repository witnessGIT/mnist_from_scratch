"""把 MNIST 的完整训练过程记录成可交互、可逐步播放的 HTML 报告。"""

import argparse
import html
import json
from pathlib import Path

import torch

import config
from mnist_project.data import create_data_loaders
from mnist_project.engine import evaluate
from mnist_project.model import cross_entropy, softmax
from mnist_project.tutorial_model import TutorialMNISTModel


STAGES = [
    ("data", "① 加载数据"), ("forward", "② 前向传播"), ("loss", "③ 计算损失"),
    ("backward", "④ 反向传播"), ("update", "⑤ 更新参数"), ("evaluate", "⑥ 测试评估"),
]


def tensor_stats(tensor: torch.Tensor) -> dict:
    """将大张量压缩成适合展示的形状和统计信息。"""
    value = tensor.detach().float()
    return {"shape": list(value.shape), "min": round(value.min().item(), 6),
            "max": round(value.max().item(), 6), "mean": round(value.mean().item(), 6),
            "std": round(value.std(unbiased=False).item(), 6)}


def make_event(stage: str, title: str, description: str, **values) -> dict:
    return {"stage": stage, "title": title, "description": description, **values}


def collect_run(use_fake_data: bool, epochs: int, max_batches: int) -> tuple[list[dict], dict]:
    """执行真实训练步骤，并记录数据、前向、损失、梯度、更新和评估。"""
    torch.manual_seed(config.RANDOM_SEED)
    use_cuda = torch.cuda.is_available() and not config.FORCE_CPU
    device = torch.device("cuda" if use_cuda else "cpu")
    train_loader, test_loader = create_data_loaders(
        config.DATA_DIR, config.BATCH_SIZE, use_fake_data,
        config.TRAIN_SAMPLE_COUNT, config.TRAIN_IMAGE_INDEX,
    )
    model = TutorialMNISTModel().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.LEARNING_RATE)
    events, history = [], []
    global_batch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_index, (images, labels) in enumerate(train_loader, start=1):
            if batch_index > max_batches:
                break
            global_batch += 1
            images, labels = images.to(device), labels.to(device)
            common = {"epoch": epoch, "batch": batch_index, "globalBatch": global_batch,
                      "image": [round(v, 4) for v in images[0, 0].detach().cpu().flatten().tolist()],
                      "label": labels[0].item(), "history": list(history)}
            events.append(make_event("data", f"第 {epoch} 轮 · 第 {batch_index} 批：加载数据",
                f"DataLoader 取出 {labels.shape[0]} 张图片；展示其中第 1 张。",
                tensors={"images": tensor_stats(images), "labels": tensor_stats(labels)}, **common))

            logits, steps = model(images, return_steps=True)
            probabilities = softmax(logits)
            common.update({
                "probabilities": [round(v, 6) for v in probabilities[0].detach().cpu().tolist()],
                "prediction": probabilities[0].argmax().item(),
                "hidden": [round(v, 5) for v in steps["hidden2_after_relu"][0, :32].detach().cpu().tolist()],
            })
            events.append(make_event("forward", "前向传播：784 → 隐藏层 → 10",
                "图片展平后经过矩阵乘法、ReLU，再得到数字 0～9 的得分与概率。",
                tensors={name: tensor_stats(value) for name, value in steps.items()}, **common))

            loss = cross_entropy(logits, labels)
            common["loss"] = round(loss.item(), 6)
            events.append(make_event("loss", f"交叉熵损失 = {loss.item():.6f}",
                "正确类别的预测概率越小，-log(正确类别概率) 就越大。",
                tensors={"logits": tensor_stats(logits), "loss": tensor_stats(loss)}, **common))

            optimizer.zero_grad()
            loss.backward()
            common["gradients"] = {name: round(parameter.grad.detach().norm().item(), 6)
                                   for name, parameter in model.named_parameters()}
            events.append(make_event("backward", "反向传播：计算每个参数的梯度",
                "autograd 按链式法则得到 d(loss)/d(W1、b1、W2、b2)。", tensors={}, **common))

            before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
            optimizer.step()
            common["updates"] = {name: round((parameter.detach() - before[name]).norm().item(), 8)
                                 for name, parameter in model.named_parameters()}
            history.append({"batch": global_batch, "loss": round(loss.item(), 6), "accuracy": None})
            common["history"] = list(history)
            events.append(make_event("update", "SGD 更新参数",
                f"执行 参数 = 参数 - {config.LEARNING_RATE} × 梯度，然后进入下一批。", tensors={}, **common))

        test_loss, accuracy = evaluate(model, test_loader, device)
        history.append({"batch": global_batch, "loss": round(test_loss, 6), "accuracy": round(accuracy, 6)})
        events.append(make_event("evaluate", f"第 {epoch} 轮评估：准确率 {accuracy:.2%}",
            f"测试集平均损失 {test_loss:.6f}；评估不计算梯度，也不修改参数。",
            epoch=epoch, batch=max_batches, globalBatch=global_batch, history=list(history),
            loss=round(test_loss, 6), accuracy=round(accuracy, 6), tensors={}))

    return events, {"device": str(device), "epochs": epochs, "batchesPerEpoch": max_batches,
                    "batchSize": config.BATCH_SIZE, "hiddenSize": config.HIDDEN_SIZE,
                    "learningRate": config.LEARNING_RATE, "fakeData": use_fake_data}


def build_html(events: list[dict], summary: dict) -> str:
    """生成无需服务器和额外资源即可打开的单文件可视化页面。"""
    payload = json.dumps(events, ensure_ascii=False).replace("</", "<\\/")
    info = html.escape(json.dumps(summary, ensure_ascii=False))
    stages = "".join(f'<div class="stage" data-stage="{key}">{label}</div>' for key, label in STAGES)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>MNIST 运行过程可视化</title><style>
:root{{--bg:#07111f;--panel:#101d30;--line:#263a55;--text:#e8f1ff;--muted:#91a7c2;--cyan:#36d7e7;--orange:#ffad42;--green:#42d392}}*{{box-sizing:border-box}}
body{{margin:0;background:linear-gradient(135deg,#07111f,#0c1628);color:var(--text);font:14px system-ui,sans-serif}}main{{max-width:1280px;margin:auto;padding:24px}}h1{{margin:0 0 6px;font-size:28px}}.subtitle{{color:var(--muted);margin-bottom:18px}}
.pipeline{{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin:18px 0}}.stage{{padding:13px 8px;text-align:center;border:1px solid var(--line);border-radius:10px;background:#0b1728;color:var(--muted)}}.stage.active{{color:#06121d;background:var(--cyan);box-shadow:0 0 20px #36d7e766;font-weight:700}}
.controls,.card{{background:#101d30cc;border:1px solid var(--line);border-radius:14px;padding:16px}}.controls{{display:flex;gap:10px;align-items:center;margin-bottom:14px}}button{{border:0;border-radius:8px;padding:9px 15px;background:var(--cyan);cursor:pointer;font-weight:700}}input{{flex:1}}#counter{{min-width:80px;text-align:right;color:var(--muted)}}
.grid{{display:grid;grid-template-columns:1.15fr 1fr 1fr;gap:14px}}.card h2{{font-size:16px;margin:0 0 12px}}.wide{{grid-column:span 2}}#digit{{width:280px;max-width:100%;image-rendering:pixelated;background:#000;border-radius:8px}}.answer{{font-size:20px;margin-top:8px}}.muted{{color:var(--muted)}}
.bars{{display:flex;align-items:end;height:230px;gap:5px;border-bottom:1px solid var(--line)}}.bar-wrap{{height:100%;flex:1;display:flex;flex-direction:column;justify-content:end;text-align:center}}.bar{{min-height:1px;background:linear-gradient(var(--cyan),#2378dd);border-radius:5px 5px 0 0}}.bar.correct{{background:linear-gradient(var(--green),#168b66)}}.bar.pred{{outline:2px solid var(--orange)}}.bar-label{{padding-top:5px}}canvas.chart{{width:100%;height:240px}}table{{width:100%;border-collapse:collapse}}td{{padding:7px;border-bottom:1px solid var(--line);text-align:left}}code{{color:var(--cyan)}}
@media(max-width:850px){{.pipeline{{grid-template-columns:repeat(2,1fr)}}.grid{{grid-template-columns:1fr}}.wide{{grid-column:auto}}}}</style></head><body><main>
<h1>MNIST 从数据到预测：运行过程可视化</h1><div class="subtitle">配置：{info}</div><div class="pipeline">{stages}</div>
<div class="controls"><button id="prev">◀ 上一步</button><button id="play">▶ 播放</button><button id="next">下一步 ▶</button><input id="slider" type="range" min="0" max="{len(events)-1}" value="0"><span id="counter"></span></div>
<div class="grid"><section class="card"><h2 id="title"></h2><p id="description" class="muted"></p><canvas id="digit" width="280" height="280"></canvas><div id="answer" class="answer"></div></section>
<section class="card wide"><h2>数字 0～9 的预测概率</h2><div id="bars" class="bars"></div></section><section class="card wide"><h2>损失与测试准确率</h2><canvas id="chart" class="chart" width="760" height="240"></canvas></section><section class="card"><h2>当前计算详情</h2><div id="details"></div></section></div>
<script>const events={payload};let index=0,timer=null;const $=id=>document.getElementById(id),slider=$('slider');
function drawDigit(a){{const c=$('digit'),x=c.getContext('2d');x.fillStyle='#000';x.fillRect(0,0,c.width,c.height);if(!a)return;for(let r=0;r<28;r++)for(let q=0;q<28;q++){{let v=Math.round(a[r*28+q]*255);x.fillStyle=`rgb(${{v}},${{v}},${{v}})`;x.fillRect(q*10,r*10,10,10)}}}}
function drawBars(e){{$('bars').innerHTML=(e.probabilities||Array(10).fill(0)).map((p,i)=>`<div class="bar-wrap"><small>${{(p*100).toFixed(1)}}%</small><div class="bar ${{i===e.label?'correct':''}} ${{i===e.prediction?'pred':''}}" style="height:${{Math.max(1,p*100)}}%"></div><div class="bar-label">${{i}}</div></div>`).join('')}}
function drawChart(a){{const c=$('chart'),x=c.getContext('2d'),w=c.width,h=c.height,p=34;x.clearRect(0,0,w,h);x.strokeStyle='#263a55';x.strokeRect(p,10,w-p-10,h-p);if(!a?.length)return;const ls=a.map(v=>v.loss),m=Math.max(...ls,1);function line(v,color,scale){{x.beginPath();x.strokeStyle=color;x.lineWidth=3;let n=0;v.forEach((z,i)=>{{if(z==null)return;let px=p+(w-p-12)*(i/Math.max(1,v.length-1)),py=10+(h-p-10)*(1-z/scale);n++?x.lineTo(px,py):x.moveTo(px,py)}});x.stroke()}}line(ls,'#36d7e7',m);line(a.map(v=>v.accuracy),'#42d392',1);x.fillStyle='#91a7c2';x.fillText(`损失（蓝，最大 ${{m.toFixed(2)}}）`,p,235);x.fillStyle='#42d392';x.fillText('测试准确率（绿）',190,235)}}
function detail(e){{let a=[];if(e.loss!=null)a.push(['损失',e.loss]);if(e.accuracy!=null)a.push(['准确率',(e.accuracy*100).toFixed(2)+'%']);for(const [k,v] of Object.entries(e.gradients||{{}}))a.push(['梯度 ‖'+k+'‖',v]);for(const [k,v] of Object.entries(e.updates||{{}}))a.push(['参数变化 '+k,v]);for(const [k,v] of Object.entries(e.tensors||{{}}))a.push([k,`形状 [${{v.shape}}] · 均值 ${{v.mean}} · 范围 ${{v.min}}～${{v.max}}`]);return '<table>'+a.map(r=>`<tr><td><code>${{r[0]}}</code></td><td>${{r[1]}}</td></tr>`).join('')+'</table>'}}
function render(){{const e=events[index];document.querySelectorAll('.stage').forEach(v=>v.classList.toggle('active',v.dataset.stage===e.stage));$('title').textContent=e.title;$('description').textContent=e.description;drawDigit(e.image);drawBars(e);drawChart(e.history);$('answer').textContent=e.label==null?'':`正确答案：${{e.label}}　当前预测：${{e.prediction??'尚未计算'}}`;$('details').innerHTML=detail(e);slider.value=index;$('counter').textContent=`${{index+1}} / ${{events.length}}`}}function move(d){{index=Math.max(0,Math.min(events.length-1,index+d));render()}}
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);slider.oninput=()=>{{index=+slider.value;render()}};$('play').onclick=()=>{{if(timer){{clearInterval(timer);timer=null;$('play').textContent='▶ 播放'}}else{{$('play').textContent='⏸ 暂停';timer=setInterval(()=>{{if(index===events.length-1){{clearInterval(timer);timer=null;$('play').textContent='▶ 播放'}}else move(1)}},1000)}}}};render();</script></main></body></html>"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 MNIST 完整运行过程的交互式可视化报告")
    parser.add_argument("--epochs", type=int, default=1, help="可视化训练轮数（默认 1）")
    parser.add_argument("--max-batches", type=int, default=5, help="每轮最多演示多少批（默认 5）")
    parser.add_argument("--real-data", action="store_true", help="使用真实 MNIST；默认用假数据快速演示")
    parser.add_argument("--output", type=Path, default=config.PROJECT_DIR / "artifacts" / "training_visualization.html")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.max_batches < 1:
        raise SystemExit("--epochs 和 --max-batches 必须大于 0")
    print("正在运行并记录训练的每一个阶段……")
    events, summary = collect_run(not args.real_data, args.epochs, args.max_batches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_html(events, summary), encoding="utf-8")
    print(f"可视化完成：{args.output}")
    print("在 Cursor 文件列表中打开该 HTML，或用浏览器打开它即可播放。")


if __name__ == "__main__":
    main()
