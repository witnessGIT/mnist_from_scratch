"""浏览器中的 MNIST 单步调试器：点击“下一步”才执行下一条训练语句。"""

import argparse
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

import config
from mnist_project.data import create_data_loaders
from mnist_project.model import cross_entropy, softmax
from mnist_project.tutorial_model import TutorialMNISTModel


SOURCE_FILES = ["train.py", "config.py", "mnist_project/data.py", "mnist_project/model.py",
                "mnist_project/tutorial_model.py", "mnist_project/engine.py",
                "visualize.py", "step_debug.py", "infer.py"]


def source_position(filename: str, text: str) -> dict:
    """根据实际源文件内容寻找语句，避免页面行号与文件修改后失配。"""
    lines = (config.PROJECT_DIR / filename).read_text(encoding="utf-8").splitlines()
    line = next((number for number, content in enumerate(lines, 1) if text in content), 1)
    return {"file": filename, "line": line}


def heatmap(tensor: torch.Tensor, name: str, rows: int | None = None, cols: int | None = None) -> dict:
    """将任意中间张量压缩成前端可绘制的二维数值网格。"""
    value = tensor.detach().float().cpu().squeeze()
    if value.ndim == 0:
        value = value.reshape(1, 1)
    elif value.ndim == 1:
        length = value.numel()
        if length == 784:
            value = value.reshape(28, 28)
        elif length == 512:
            value = value.reshape(16, 32)  # 512 个特征排成 16×32，仅用于看数值分布。
        elif length == 128:
            value = value.reshape(8, 16)
        elif length == 10:
            value = value.reshape(2, 5)  # 十个类别按两行五列展示，类别顺序仍为 0～9。
        else:
            value = value.reshape(1, length)
    elif value.ndim > 2:
        value = value.reshape(value.shape[-2], value.shape[-1])
    rows = min(rows or 32, value.shape[0])
    cols = min(cols or 32, value.shape[1])
    if value.shape[0] > rows:
        row_index = torch.linspace(0, value.shape[0] - 1, rows).long()
        value = value[row_index]
    if value.shape[1] > cols:
        col_index = torch.linspace(0, value.shape[1] - 1, cols).long()
        value = value[:, col_index]
    return {"name": name, "rows": value.shape[0], "cols": value.shape[1],
            "values": [round(x, 6) for x in value.flatten().tolist()],
            "min": round(value.min().item(), 6), "max": round(value.max().item(), 6)}


def batch_images(images: torch.Tensor, labels: torch.Tensor) -> list[dict]:
    """将当前批次的所有图片转成页面可画的小型灰度图数据。"""
    return [{"pixels": [round(x, 4) for x in image[0].detach().cpu().flatten().tolist()],
             "label": label.item(), "index": index + 1}
            for index, (image, label) in enumerate(zip(images, labels))]


def per_image_heatmaps(tensor: torch.Tensor, stage: str, conversion: str) -> list[dict]:
    """每张图片同时生成数值热力图和按一维特征反向排列的灰度特征图片。"""
    visuals = []
    for index, row in enumerate(tensor):
        prefix = f"图片 #{index + 1} · {stage} · {conversion}"
        visuals.append(heatmap(row, prefix + " · 数值热力图"))
        visuals.append(feature_image(row, prefix + " · 特征图片"))
    return visuals


def feature_image(tensor: torch.Tensor, name: str) -> dict:
    """把 N 个一维特征按最接近正方形的尺寸反向排列成图片。"""
    value = tensor.detach().float().cpu().flatten()
    length = value.numel()
    side = math.ceil(math.sqrt(length))  # 例如 64→8，512→23，784→28，10→4。
    padded = side * side - length
    if padded:
        value = torch.cat([value, torch.zeros(padded)])
    return {"name": name, "rows": side, "cols": side, "mode": "feature",
            "originalLength": length, "padded": padded,
            "values": [round(x, 6) for x in value.tolist()],
            "min": round(tensor.detach().float().min().item(), 6),
            "max": round(tensor.detach().float().max().item(), 6)}


def stats(value: torch.Tensor) -> dict:
    number = value.detach().float()
    return {"shape": list(number.shape), "min": round(number.min().item(), 6),
            "max": round(number.max().item(), 6), "mean": round(number.mean().item(), 6)}


def debug_session(real_data: bool):
    """每个 yield 都是一个真正的暂停点；恢复后才执行下一条语句。"""
    torch.manual_seed(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() and not config.FORCE_CPU else "cpu")
    state = {"line": 1, "file": "train.py", "status": "ready", "message": "调试器已就绪，点击“下一步”开始。",
             "device": str(device), "variables": {}}
    yield state

    train_loader, _ = create_data_loaders(config.DATA_DIR, config.BATCH_SIZE, not real_data, config.TRAIN_SAMPLE_COUNT,
                                           config.TRAIN_IMAGE_INDEX)
    state = {**state, **source_position("train.py", "train_loader, test_loader = create_data_loaders"),
             "status": "paused", "message": "训练集已创建：共 64 张图片，每批 8 张。",
             "variables": {"len(train_loader.dataset)": len(train_loader.dataset),
                           "batch_size": config.BATCH_SIZE, "batches_per_epoch": len(train_loader)}}
    yield state

    images, labels = next(iter(train_loader))
    state = {**state, **source_position("mnist_project/engine.py", "for images, labels in loader"),
             "message": "DataLoader 返回第 1 批数据，共 8 张图片。",
             "image": [round(x, 4) for x in images[0, 0].flatten().tolist()], "label": labels[0].item(),
             "batchImages": batch_images(images, labels),
             "visuals": [heatmap(images[:, 0].reshape(images.shape[0], -1), "整批输入像素（8×784 采样）")],
             "variables": {"images": stats(images), "labels": stats(labels)}}
    yield state

    images, labels = images.to(device), labels.to(device)
    state = {**state, **source_position("mnist_project/engine.py", "images, labels = images.to(device)"),
             "message": f"图片和标签已移动到 {device}。",
             "variables": {"images": stats(images), "labels": stats(labels)}}
    yield state

    model = TutorialMNISTModel().to(device)
    state = {**state, **source_position("train.py", "model = TutorialMNISTModel"), "message": "官方教程三层模型已初始化：784→512→512→10。",
             "visuals": [heatmap(model.linear_relu_stack[0].weight, "第 1 层权重 · [512,784]（采样）"),
                         heatmap(model.linear_relu_stack[2].weight, "第 2 层权重 · [512,512]（采样）"),
                         heatmap(model.linear_relu_stack[4].weight, "第 3 层权重 · [10,512]（采样）")],
             "variables": {name: stats(p) for name, p in model.named_parameters()}}
    yield state

    optimizer = torch.optim.SGD(model.parameters(), lr=config.LEARNING_RATE)
    state = {**state, **source_position("train.py", "optimizer = torch.optim.SGD"), "message": "SGD 优化器已创建。",
             "variables": {"learning_rate": config.LEARNING_RATE}}
    yield state

    for batch_index, (images, labels) in enumerate(train_loader, start=1):
        images, labels = images.to(device), labels.to(device)
        pixels = images.reshape(images.shape[0], 28 * 28)
        state = {**state, **source_position("mnist_project/model.py", "pixels = images.reshape"),
                 "epoch": 1, "batch": batch_index,
                 "image": [round(x, 4) for x in images[0, 0].detach().cpu().flatten().tolist()],
                 "label": labels[0].item(),
                 "batchImages": batch_images(images, labels),
                 "message": f"第 {batch_index}/8 批：8 张 28×28 图片展平为 784 个像素。",
                 "visuals": per_image_heatmaps(pixels, "展平像素", "[1,28,28] → [784]"),
                 "variables": {"pixels": stats(pixels)}}
        yield state

        hidden1_before_relu = model.linear_relu_stack[0](pixels)
        state = {**state, **source_position("mnist_project/tutorial_model.py", "hidden1_before_relu ="),
                 "message": "第 1 个 Linear：每张图从 784 个像素转换为 512 个特征。",
                 "visuals": per_image_heatmaps(hidden1_before_relu, "第一隐藏层（ReLU 前）", "[784] → [512]"),
                 "variables": {"hidden1_before_relu": stats(hidden1_before_relu)}}
        yield state

        hidden1 = model.linear_relu_stack[1](hidden1_before_relu)
        state = {**state, **source_position("mnist_project/tutorial_model.py", "hidden1 = self.linear_relu_stack"),
                 "message": "第 1 个 ReLU：负数变 0；每张图仍有 512 个特征。",
                 "visuals": per_image_heatmaps(hidden1, "第一隐藏层（ReLU 后）", "[512] → [512]"),
                 "variables": {"hidden1": stats(hidden1),
                               "active_neurons": int((hidden1 > 0).sum().item())}}
        yield state

        hidden2_before_relu = model.linear_relu_stack[2](hidden1)
        state = {**state, **source_position("mnist_project/tutorial_model.py", "hidden2_before_relu ="),
                 "message": "第 2 个 Linear：512 个第一层特征重新组合为 512 个更高层特征。",
                 "visuals": per_image_heatmaps(hidden2_before_relu, "第二隐藏层（ReLU 前）", "[512] → [512]"),
                 "variables": {"hidden2_before_relu": stats(hidden2_before_relu)}}
        yield state

        hidden2 = model.linear_relu_stack[3](hidden2_before_relu)
        state = {**state, **source_position("mnist_project/tutorial_model.py", "hidden2 = self.linear_relu_stack"),
                 "message": "第 2 个 ReLU：再次把负数变为 0；尺寸仍为 512。",
                 "visuals": per_image_heatmaps(hidden2, "第二隐藏层（ReLU 后）", "[512] → [512]"),
                 "variables": {"hidden2": stats(hidden2)}}
        yield state

        logits = model.linear_relu_stack[4](hidden2)
        state = {**state, **source_position("mnist_project/tutorial_model.py", "logits = self.linear_relu_stack[4]"),
                 "message": "第 3 个 Linear：每张图从 512 个特征转换成 10 个类别得分。",
                 "visuals": per_image_heatmaps(logits, "输出 logits", "[512] → [10]"),
                 "variables": {"logits": stats(logits)}}
        yield state

        probabilities = softmax(logits)
        probability_values = [round(x, 6) for x in probabilities[0].detach().cpu().tolist()]
        state = {**state, **source_position("mnist_project/model.py", "return exponentials /"),
                 "message": "Softmax 把得分转换成总和为 1 的概率。",
                 "visuals": per_image_heatmaps(probabilities, "Softmax 概率", "[10] → [10]，每图总和=1"),
                 "probabilities": probability_values, "prediction": probabilities[0].argmax().item(),
                 "variables": {"probabilities": stats(probabilities)}}
        yield state

        loss = cross_entropy(logits, labels)
        state = {**state, **source_position("mnist_project/model.py", "return (-torch.log"),
                 "message": "已根据正确答案计算交叉熵。", "loss": round(loss.item(), 6),
                 "visuals": per_image_heatmaps(probabilities, "用于交叉熵的概率", "[10]，读取正确标签位置"),
                 "variables": {"loss": round(loss.item(), 6)}}
        yield state

        optimizer.zero_grad()
        state = {**state, **source_position("mnist_project/engine.py", "optimizer.zero_grad()"),
                 "message": "上一轮梯度已清零。", "visuals": [],
                 "variables": {name + ".grad": None if p.grad is None else stats(p.grad)
                               for name, p in model.named_parameters()}}
        yield state

        loss.backward()
        state = {**state, **source_position("mnist_project/engine.py", "loss.backward()"),
                 "message": "反向传播完成，每个参数现在都有梯度。",
                 "visuals": [heatmap(parameter.grad, f"{name} 梯度 · 形状 {list(parameter.grad.shape)}（采样）")
                             for name, parameter in model.named_parameters()],
                 "gradients": {name: round(p.grad.norm().item(), 6) for name, p in model.named_parameters()},
                 "variables": {name + ".grad": stats(p.grad) for name, p in model.named_parameters()}}
        yield state

        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        optimizer.step()
        state = {**state, **source_position("mnist_project/engine.py", "optimizer.step()"),
                 "message": "SGD 已根据梯度修改模型参数。",
                 "visuals": [heatmap(parameter, f"更新后 {name} · 形状 {list(parameter.shape)}（采样）")
                             for name, parameter in model.named_parameters()],
                 "updates": {name: round((p.detach() - before[name]).norm().item(), 8)
                             for name, p in model.named_parameters()},
                 "variables": {name: stats(p) for name, p in model.named_parameters()}}
        yield state

        with torch.no_grad():
            new_logits = model(images)
            new_probabilities = softmax(new_logits)
        state = {**state, **source_position("mnist_project/engine.py", "predictions = logits.argmax"),
                 "message": f"第 {batch_index}/8 批更新结束；已累计训练 {batch_index * 8}/64 张图片。",
                 "visuals": per_image_heatmaps(new_probabilities, "参数更新后的概率", "[10]，每图总和=1"),
                 "probabilities": [round(x, 6) for x in new_probabilities[0].cpu().tolist()],
                 "prediction": new_probabilities[0].argmax().item(),
                 "variables": {"prediction": new_probabilities[0].argmax().item(), "correct_label": labels[0].item()}}
        yield state

    yield {**state, "status": "finished", "message": "训练已完成。点击“重新开始”可再次运行。"}


class Controller:
    def __init__(self, real_data: bool):
        self.real_data = real_data
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.generator = debug_session(self.real_data)
        self.state = next(self.generator)
        self.step_number = 0
        self.state["stepNumber"] = self.step_number

    def step(self):
        with self.lock:
            if self.state["status"] != "finished":
                try:
                    self.state = next(self.generator)
                    self.step_number += 1
                    self.state["stepNumber"] = self.step_number
                except StopIteration:
                    self.state = {**self.state, "status": "finished", "stepNumber": self.step_number}
            return self.state


PAGE = r"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>MNIST 源码可视化调试器</title><style>
:root{--bg:#07101c;--panel:#101c2d;--border:#263a55;--text:#eaf2ff;--muted:#8fa6c3;--cyan:#3dd9e8;--yellow:#ffd166}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px system-ui}main{max-width:1600px;margin:auto;padding:18px}header,.toolbar,.pager{display:flex;justify-content:space-between;align-items:center}.toolbar{position:sticky;top:0;z-index:5;background:#07101cf2;padding:10px 0}.actions{display:flex;gap:9px;align-items:center}.badge{padding:7px 12px;border-radius:20px;background:#192943;color:var(--cyan)}button{border:0;border-radius:8px;padding:10px 16px;font-weight:700;cursor:pointer;background:var(--cyan)}button.secondary{background:#263a55;color:white}.layout{display:grid;grid-template-columns:minmax(560px,1.15fr) minmax(470px,1fr);gap:12px}.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;overflow:hidden}.card-title{padding:10px 14px;border-bottom:1px solid var(--border);font-weight:700}.help{padding:8px 13px;color:var(--muted);font-size:12px;line-height:1.55;background:#0a1727;border-bottom:1px solid var(--border)}.tabs{display:flex;gap:2px;overflow-x:auto;background:#091524;padding:6px}.tab{background:#17263a;color:var(--muted);padding:7px 10px;white-space:nowrap;font:12px ui-monospace,monospace}.tab.active{background:#29415d;color:white}.source{height:390px;overflow:auto;font:13px/1.62 ui-monospace,monospace;padding:7px 0}.source-line{display:flex;white-space:pre;min-width:max-content;border-left:4px solid transparent}.source-line .number{width:48px;flex:none;text-align:right;padding-right:12px;color:#536b88;user-select:none}.source-line .text{padding-right:20px}.source-line.active{background:#ffd1661b;border-left-color:var(--yellow);color:#fff4c4}.pager{padding:7px 10px;border-top:1px solid var(--border);background:#091524}.pager button{padding:6px 11px}.side{display:grid;gap:12px;align-content:start}.message{padding:13px;font-size:16px;color:var(--yellow);min-height:50px}.visual-grid,.trend-grid{display:grid;grid-template-columns:repeat(2,minmax(180px,1fr));gap:10px;padding:12px}.visual,.trend{background:#081321;border:1px solid var(--border);border-radius:9px;padding:9px}.visual h3,.trend h3{font-size:12px;margin:0 0 7px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.item-help{font-size:11px;line-height:1.45;color:#9fb2ca;margin-top:6px}.visual canvas{width:100%;height:130px;image-rendering:pixelated;background:#06101c}.trend canvas{width:100%;height:70px}.range{font-size:11px;color:var(--muted);margin-top:5px}.legend{padding:10px 13px;line-height:1.6;color:var(--muted);background:#0a1727}.legend-scale{display:inline-block;width:120px;height:10px;margin:0 7px;border-radius:5px;background:linear-gradient(90deg,rgb(25,55,130),rgb(45,200,210),rgb(255,130,60))}.batch-images{display:grid;grid-template-columns:repeat(8,1fr);gap:7px;padding:10px}.thumb{text-align:center;font-size:11px;color:var(--muted)}.thumb canvas{width:52px;height:52px;image-rendering:pixelated;background:#000;border:1px solid var(--border)}.bars{height:170px;display:flex;align-items:end;gap:3px;padding:10px}.bw{height:100%;flex:1;display:flex;flex-direction:column;justify-content:end;text-align:center;font-size:11px}.bar{background:linear-gradient(var(--cyan),#247be0);min-height:2px}.bar.correct{background:linear-gradient(#58e4a7,#158b62)}.bar.pred{outline:2px solid #ff9f43}.variables{max-height:300px;overflow:auto;padding:0 10px 10px}table{width:100%;border-collapse:collapse}td{padding:6px;border-bottom:1px solid var(--border);vertical-align:top}td:first-child{color:var(--cyan);font-family:monospace}td.explain{color:var(--muted);font-size:11px;max-width:220px}.muted{color:var(--muted)}@media(max-width:1050px){.layout{grid-template-columns:1fr}.source{height:360px}}@media(max-width:600px){.batch-images{grid-template-columns:repeat(4,1fr)}}</style></head><body><main>
<header><div><h1>MNIST 完整源码 · 单步可视化调试器</h1><div class="muted">左侧显示项目真实源码，右侧把每一步中间张量绘制成图像</div></div><span id="status" class="badge">准备</span></header>
<div class="toolbar"><div class="actions"><button id="next">下一步（F10）</button><button id="reset" class="secondary">重新开始</button></div><span id="position" class="muted"></span></div>
<div class="layout"><section><div class="card"><div class="card-title">完整项目源码</div><div class="help">文件标签用于切换项目中的真实 Python 文件；黄色行是程序当前执行后暂停的位置。每页显示 25 行，可用按钮或鼠标滚轮翻页。点击“下一步”后，程序只执行一个教学步骤并再次暂停。</div><div id="tabs" class="tabs"></div><div id="source" class="source"></div><div class="pager"><button id="pagePrev" class="secondary">← 上一页</button><span id="pageInfo" class="muted"></span><button id="pageNext" class="secondary">下一页 →</button></div></div><div class="card" style="margin-top:12px"><div class="card-title">全部数值变化趋势</div><div class="help">每个小图追踪一个数值随暂停点的变化。横轴从左到右表示调试步骤推进；纵轴在该数值自身的最小值和最大值间缩放。损失下降通常表示模型正在学习，梯度接近零可能表示该参数本步变化很小。</div><div id="trends" class="trend-grid"></div></div></section><section class="side"><div class="card"><div class="card-title">当前状态</div><div class="help">这里用自然语言解释刚执行的语句。状态为“已暂停”时，后端训练线程不会继续，直到你点击“下一步”或按 F10。</div><div id="message" class="message"></div></div><div class="card"><div class="card-title">当前训练批次：8 张原始图片</div><div class="help">每张图是 28×28 的 MNIST 灰度图，像素范围为 0～1：黑色接近 0，白色接近 1。标签是监督学习使用的正确答案；8 张图会同时参与一次梯度更新。</div><div id="batchImages" class="batch-images"></div></div><div class="card"><div class="card-title">中间状态热力图</div><div class="legend"><b>颜色说明：</b>原始 MNIST 图片保持黑白灰度；中间张量使用彩色热力图。<span class="legend-scale"></span>蓝色表示较小或负值，青色表示中间值，橙红色表示较大正值。每张图下方标有实际最小值和最大值；每一行通常对应批次中的一张图片。</div><div id="visuals" class="visual-grid"></div></div><div class="card"><div class="card-title">数字 0～9 预测概率（当前批次第 1 张）</div><div class="help">柱子越高表示模型越相信该数字。绿色柱代表正确标签，橙色边框代表当前预测；两者重合表示该图片预测正确。十根柱子的概率之和等于 100%。</div><div id="bars" class="bars"></div><div id="answer" class="message"></div></div><div class="card"><div class="card-title">局部变量 / 梯度 / 参数更新</div><div class="help">形状描述张量各维大小；均值和范围用于观察数值尺度。梯度是损失对参数的导数，决定更新方向；参数变化量是本次 SGD 实际移动的欧氏距离。</div><div id="variables" class="variables"></div></div></section></div></main>
<script>const SOURCES=__SOURCES__;const $=x=>document.getElementById(x);let currentFile=Object.keys(SOURCES)[0],lastState=null;function esc(s){let d=document.createElement('div');d.textContent=s;return d.innerHTML}function tabs(){ $('tabs').innerHTML=Object.keys(SOURCES).map(f=>`<button class="tab ${f===currentFile?'active':''}" data-file="${f}">${f}</button>`).join('');document.querySelectorAll('.tab').forEach(x=>x.onclick=()=>{currentFile=x.dataset.file;drawSource(lastState)})}function drawSource(s){tabs();$('source').innerHTML=SOURCES[currentFile].map((text,i)=>`<div class="source-line ${s&&s.file===currentFile&&s.line===i+1?'active':''}" data-line="${i+1}"><span class="number">${i+1}</span><span class="text">${esc(text)||' '}</span></div>`).join('');let active=document.querySelector('.source-line.active');if(active)active.scrollIntoView({block:'center'})}function color(v,min,max){if(max===min)return'rgb(30,80,130)';let t=(v-min)/(max-min);if(t<.5){let q=t*2;return`rgb(${Math.round(25+20*q)},${Math.round(55+145*q)},${Math.round(130+80*q)})`}let q=(t-.5)*2;return`rgb(${Math.round(45+210*q)},${Math.round(200-70*q)},${Math.round(210-150*q)})`}function heat(v,n){let c=document.createElement('canvas');c.width=Math.max(120,v.cols*8);c.height=Math.max(80,v.rows*8);let x=c.getContext('2d'),cw=c.width/v.cols,ch=c.height/v.rows;v.values.forEach((z,i)=>{x.fillStyle=color(z,v.min,v.max);x.fillRect((i%v.cols)*cw,Math.floor(i/v.cols)*ch,Math.ceil(cw),Math.ceil(ch))});n.appendChild(c)}function drawVisuals(s){$('visuals').innerHTML='';(s.visuals||[]).forEach(v=>{let n=document.createElement('div');n.className='visual';n.innerHTML=`<h3>${v.name} · ${v.rows}×${v.cols}</h3>`;heat(v,n);n.insertAdjacentHTML('beforeend',`<div class="range">最小 ${v.min}　最大 ${v.max}</div>`);$('visuals').appendChild(n)});if(!(s.visuals||[]).length)$('visuals').innerHTML='<div class="muted">执行下一步后，中间张量将在这里转成热力图。</div>'}function render(s){lastState=s;if(s.file!==currentFile){currentFile=s.file}drawSource(s);$('message').textContent=s.message;$('status').textContent=s.status==='finished'?'已完成':s.status==='ready'?'准备':'已暂停';$('position').textContent=`${s.file}:${s.line}`+(s.epoch?`　训练轮次 ${s.epoch} / __EPOCHS__`:'');drawVisuals(s);$('answer').textContent=s.label==null?'':`正确答案：${s.label}　当前预测：${s.prediction??'尚未计算'}　损失：${s.loss??'尚未计算'}`;$('bars').innerHTML=(s.probabilities||Array(10).fill(0)).map((p,i)=>`<div class="bw"><small>${(p*100).toFixed(1)}%</small><div class="bar ${i===s.label?'correct':''} ${i===s.prediction?'pred':''}" style="height:${Math.max(1,p*100)}%"></div><b>${i}</b></div>`).join('');let rows=[];for(let[k,v]of Object.entries(s.variables||{}))rows.push([k,typeof v==='object'?JSON.stringify(v):v]);for(let[k,v]of Object.entries(s.gradients||{}))rows.push(['梯度 ‖'+k+'‖',v]);for(let[k,v]of Object.entries(s.updates||{}))rows.push(['参数变化 '+k,v]);$('variables').innerHTML='<table>'+rows.map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td></tr>`).join('')+'</table>';$('next').disabled=s.status==='finished'}async function call(path){$('next').disabled=true;let s=await fetch(path,{method:'POST'}).then(r=>r.json());render(s);if(s.status!=='finished')$('next').disabled=false}$('next').onclick=()=>call('/next');$('reset').onclick=()=>call('/reset');document.onkeydown=e=>{if(e.key==='F10'){e.preventDefault();$('next').click()}};fetch('/state').then(r=>r.json()).then(render);</script></body></html>"""

# 第二段脚本增强源码分页和所有标量的趋势小图，同时保留上面的基础交互。
PAGE = PAGE.replace("</body>", r"""<script>
let sourcePage=0;const pageSize=25;let valueHistory={},seenStep=-1;
heat=function(v,n){let c=document.createElement('canvas');c.width=Math.max(120,v.cols*8);c.height=Math.max(80,v.rows*8);let x=c.getContext('2d'),cw=c.width/v.cols,ch=c.height/v.rows,limit=v.originalLength??v.values.length,m=Math.max(Math.abs(v.min),Math.abs(v.max),1e-12);v.values.forEach((z,i)=>{if(i>=limit){x.fillStyle='#5b6472'}else if(v.mode==='feature'){let q;if(v.min>=0)q=Math.round(255*z/Math.max(v.max,1e-12));else q=Math.round(127+127*z/m);q=Math.max(0,Math.min(255,q));x.fillStyle=`rgb(${q},${q},${q})`}else{x.fillStyle=color(z,v.min,v.max)}x.fillRect((i%v.cols)*cw,Math.floor(i/v.cols)*ch,Math.ceil(cw),Math.ceil(ch))});n.appendChild(c)};
tabs=function(){
  $('tabs').innerHTML=Object.keys(SOURCES).map(f=>`<button class="tab ${f===currentFile?'active':''}" data-file="${f}">${f}</button>`).join('');
  document.querySelectorAll('.tab').forEach(x=>x.onclick=()=>{currentFile=x.dataset.file;sourcePage=0;drawSource(lastState)});
};
drawSource=function(s){
  tabs();const lines=SOURCES[currentFile],pages=Math.max(1,Math.ceil(lines.length/pageSize));
  if(s&&s.file===currentFile&&s.line>0)sourcePage=Math.floor((s.line-1)/pageSize);
  sourcePage=Math.max(0,Math.min(pages-1,sourcePage));const start=sourcePage*pageSize;
  $('source').innerHTML=lines.slice(start,start+pageSize).map((text,i)=>{let number=start+i+1;return `<div class="source-line ${s&&s.file===currentFile&&s.line===number?'active':''}"><span class="number">${number}</span><span class="text">${esc(text)||' '}</span></div>`}).join('');
  $('pageInfo').textContent=`第 ${sourcePage+1} / ${pages} 页 · 第 ${start+1}～${Math.min(start+pageSize,lines.length)} 行`;
  $('pagePrev').disabled=sourcePage===0;$('pageNext').disabled=sourcePage===pages-1;
};
$('pagePrev').onclick=()=>{sourcePage--;drawSource(lastState)};$('pageNext').onclick=()=>{sourcePage++;drawSource(lastState)};
$('source').addEventListener('wheel',e=>{if(Math.abs(e.deltaY)>20){e.preventDefault();sourcePage+=e.deltaY>0?1:-1;drawSource(lastState)}},{passive:false});
function scalarValues(s){let out={};function walk(prefix,v){if(typeof v==='number'&&Number.isFinite(v))out[prefix]=v;else if(v&&typeof v==='object'&&!Array.isArray(v))for(let[k,x]of Object.entries(v))walk(prefix?prefix+'.'+k:k,x)}walk('变量',s.variables||{});walk('梯度',s.gradients||{});walk('参数变化',s.updates||{});if(s.loss!=null)out['损失']=s.loss;(s.probabilities||[]).forEach((v,i)=>out['概率.'+i]=v);return out}
function spark(values,node){let c=document.createElement('canvas');c.width=220;c.height=70;let x=c.getContext('2d'),min=Math.min(...values),max=Math.max(...values);if(min===max){min-=1;max+=1}x.strokeStyle='#263a55';x.strokeRect(0,0,220,70);x.beginPath();x.strokeStyle='#3dd9e8';x.lineWidth=2;values.forEach((v,i)=>{let px=4+(212*i/Math.max(1,values.length-1)),py=4+62*(1-(v-min)/(max-min));i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke();node.appendChild(c)}
function explain(name){if(name.includes('特征图片'))return'把该图片的一维中间向量按顺序逐行填回接近正方形的网格；它不是现实照片，而是神经元强弱的空间化排列。相邻格只代表相邻编号，不代表真实空间位置。';if(name.includes('数值热力图'))return'同一组中间数值的彩色版本，颜色强调正负和相对大小，便于发现激活、稀疏和异常值。';if(name.includes('pixels')||name.includes('输入像素')||name.includes('展平'))return'原始 28×28 像素被排成 784 个数；只改变形状，不改变像素值。';if(name.includes('hidden_before')||name.includes('激活前')||name.includes('ReLU 前'))return'线性层矩阵乘法加偏置的结果，可正可负，是 ReLU 的输入。';if(name.includes('hidden')||name.includes('隐藏层')||name.includes('ReLU'))return'ReLU 将负值截成 0，保留正值；亮区表示被当前图片激活的神经元。';if(name.includes('logits')||name.includes('输出得分'))return'模型对 0～9 的原始评分，尚不是概率；最大值决定当前预测。';if(name.includes('概率')||name.includes('probabilities'))return'Softmax 后的十类概率，总和为 1；值越大表示模型越相信该类别。';if(name.includes('weight')||name.includes('权重'))return'线性层的连接参数矩阵；页面只采样一部分格子以控制显示尺寸。';if(name.includes('梯度')||name.includes('grad'))return'梯度表示损失对该参数的敏感程度；绝对值越大，本次更新影响通常越明显。';if(name.includes('参数变化')||name.includes('更新'))return'SGD 执行“参数减去学习率乘梯度”后产生的实际变化。';if(name.includes('loss')||name.includes('损失'))return'交叉熵衡量预测和正确答案的差距；通常越小越好。';if(name.includes('shape')||name.includes('形状'))return'张量各维度的大小；第一维 8 表示当前批次有 8 张图片。';if(name.includes('mean')||name.includes('均值'))return'张量全部元素的平均值，用来观察整体数值中心。';if(name.includes('min')||name.includes('max')||name.includes('范围'))return'张量中的最小值或最大值，用来判断数值尺度和是否出现异常。';if(name.includes('active_neurons'))return'ReLU 输出中大于 0 的元素数量，表示本批被激活的神经元总数。';if(name.includes('learning_rate'))return'学习率控制 SGD 每次沿梯度方向移动的步幅。';if(name.includes('prediction'))return'十个类别中概率最大者的下标，即模型给出的答案。';if(name.includes('label'))return'数据集提供的正确数字，用于计算训练损失。';return'这是当前语句产生或使用的数值；观察它随单步执行的变化可理解数据流。'}
function tensorMeaning(name){if(name.includes('images'))return'当前批次 8 张输入图片的像素张量 [8,1,28,28]';if(name.includes('labels'))return'当前批次 8 个正确数字标签';if(name.includes('pixels'))return'8 张图片展平后的像素张量 [8,784]';if(name.includes('hidden1_before'))return'第一个 Linear(784→512) 的输出、进入 ReLU 之前的特征';if(name.includes('hidden1'))return'第一个 ReLU 后的 512 维特征，所有值都不小于 0';if(name.includes('hidden2_before'))return'第二个 Linear(512→512) 的输出、进入第二个 ReLU 前的特征';if(name.includes('hidden2'))return'第二个 ReLU 后送入分类层的 512 维高级特征';if(name.includes('logits'))return'第三个 Linear(512→10) 输出的十类原始得分';if(name.includes('probabilities'))return'Softmax 输出的十类概率张量，每张图的十项之和为 1';if(name.includes('linear_relu_stack.0.weight'))return'第一层 Linear(784→512) 的 512×784 权重矩阵';if(name.includes('linear_relu_stack.0.bias'))return'第一层 Linear(784→512) 的 512 个偏置';if(name.includes('linear_relu_stack.2.weight'))return'第二层 Linear(512→512) 的 512×512 权重矩阵';if(name.includes('linear_relu_stack.2.bias'))return'第二层 Linear(512→512) 的 512 个偏置';if(name.includes('linear_relu_stack.4.weight'))return'输出层 Linear(512→10) 的 10×512 权重矩阵';if(name.includes('linear_relu_stack.4.bias'))return'输出层 Linear(512→10) 的 10 个类别偏置';return'当前训练步骤中的张量'}
function simpleTrendTitle(name){let base=name.replace(/^变量\./,'').replace(/^梯度\./,'').replace(/^参数变化\./,''),part='数值';if(base.includes('hidden1_before_relu'))part='第1层ReLU前';else if(base.includes('hidden1'))part='第1层ReLU后';else if(base.includes('hidden2_before_relu'))part='第2层ReLU前';else if(base.includes('hidden2'))part='第2层ReLU后';else if(base.includes('images'))part='输入图片';else if(base.includes('labels'))part='正确标签';else if(base.includes('pixels'))part='展平像素';else if(base.includes('logits'))part='输出得分';else if(base.includes('probabilities'))part='预测概率';else if(base.includes('linear_relu_stack.0.weight'))part='第1层权重';else if(base.includes('linear_relu_stack.0.bias'))part='第1层偏置';else if(base.includes('linear_relu_stack.2.weight'))part='第2层权重';else if(base.includes('linear_relu_stack.2.bias'))part='第2层偏置';else if(base.includes('linear_relu_stack.4.weight'))part='第3层权重';else if(base.includes('linear_relu_stack.4.bias'))part='第3层偏置';else if(name==='损失'||base==='loss')part='平均损失';else if(base.includes('active_neurons'))part='激活神经元数';else if(base.includes('learning_rate'))part='学习率';else if(base.includes('prediction'))part='预测数字';else if(base.includes('correct_label'))part='正确数字';else if(base.includes('batch_size'))part='每批图片数';else if(base.includes('batches_per_epoch'))part='每轮批次数';else if(base.includes('len(train_loader.dataset)'))part='训练图片总数';let suffix='';if(name.startsWith('梯度.'))suffix='梯度大小';else if(name.startsWith('参数变化.'))suffix='更新量';else if(/\.min$/.test(name))suffix='最小值';else if(/\.max$/.test(name))suffix='最大值';else if(/\.mean$/.test(name))suffix='平均值';else if(/\.std$/.test(name))suffix='波动大小';let digit=name.match(/^概率\.(\d)$/);if(digit)return`${name}（数字${digit[1]}概率）`;return`${name}（${part}${suffix}）`}
function trendExplain(name){let digit=name.match(/^概率\.(\d)$/);if(digit)return`当前批次第 1 张图片被预测为数字 ${digit[1]} 的 Softmax 概率。十类概率总和为 1；该曲线升高表示模型越来越相信这一类别。`;if(name==='损失'||name.includes('变量.loss'))return'当前 8 张图片的平均交叉熵损失。它读取每张图正确类别的概率并计算 -log，再对 8 张取平均；下降通常表示本批预测正在改善。';if(name.includes('learning_rate'))return'固定学习率，当前为 SGD 更新公式中的步长：参数新值 = 参数旧值 - 学习率 × 梯度。它通常不会随步骤变化。';if(name.includes('active_neurons'))return'当前批次 ReLU 输出中大于 0 的元素总数。增减表示被激活的特征数量变化，不直接等同于准确率。';if(name.includes('prediction'))return'当前批次第 1 张图的预测类别编号，即十个概率中最大值的位置。它是离散类别，折线跳变表示预测答案改变。';if(name.includes('correct_label'))return'当前批次第 1 张图的正确标签。它来自 MNIST 数据集，不由模型计算；批次切换时可能改变。';if(name.includes('len(train_loader.dataset)'))return'本次教学训练实际使用的样本总数，固定为 64。';if(name.includes('batch_size'))return'一次参数更新同时处理的图片数，固定为 8。';if(name.includes('batches_per_epoch'))return'64 张图片按每批 8 张划分后的批次数，固定为 8。';if(name.startsWith('梯度.')){let target=name.replace('梯度.','');return`${tensorMeaning(target)}的梯度 L2 范数，即所有梯度平方和再开方。越大表示损失对该参数整体越敏感；异常巨大可能导致更新不稳定。`};if(name.startsWith('参数变化.')){let target=name.replace('参数变化.','');return`${tensorMeaning(target)}在本次 optimizer.step() 后实际改变量的 L2 范数。它约等于学习率乘梯度范数；为 0 表示本步没有改变。`};let stat=name.match(/\.(min|max|mean|std)$/);if(stat){let base=name.slice(0,-stat[0].length),meaning=tensorMeaning(base),word={min:'最小值',max:'最大值',mean:'算术平均值',std:'标准差'}[stat[1]],detail={min:'用于观察最负或最低的元素；持续快速下降可能表示数值发散。',max:'用于观察最强激活或最大参数；快速增大可能表示数值发散。',mean:'表示所有元素的整体中心，但正负值可能互相抵消。',std:'表示元素围绕均值的离散程度；越大说明数值分布越分散。'}[stat[1]];return`${meaning}的${word}。${detail}`};return`${tensorMeaning(name)}的当前标量记录。横轴只在该数值实际出现的暂停点增加一个记录。`}
drawVisuals=function(s){$('visuals').innerHTML='';(s.visuals||[]).forEach(v=>{let n=document.createElement('div');n.className='visual';let layout=v.mode==='feature'?` · ${v.originalLength} 个数反排为 ${v.rows}×${v.cols}${v.padded?`，补 ${v.padded} 格`:''}`:` · ${v.rows}×${v.cols}`;n.innerHTML=`<h3 title="${v.name}">${v.name}${layout}</h3>`;heat(v,n);let note=v.mode==='feature'?(v.min>=0?'灰度：黑=0，白=最大值':'灰度：黑=负值，灰=0，白=正值'):'彩色：蓝=小/负，青=中间，橙红=大/正';n.insertAdjacentHTML('beforeend',`<div class="range">最小 ${v.min}　最大 ${v.max}<br>${note}${v.padded?'；灰蓝格是补齐位置':''}</div><div class="item-help">${explain(v.name)}</div>`);$('visuals').appendChild(n)});if(!(s.visuals||[]).length)$('visuals').innerHTML='<div class="muted">执行下一步后，中间张量将在这里转成热力图和特征图片。</div>'};
function drawTrends(s){if(s.stepNumber!==seenStep){seenStep=s.stepNumber;for(let[k,v]of Object.entries(scalarValues(s)))(valueHistory[k]??=[]).push(v)}$('trends').innerHTML='';let entries=Object.entries(valueHistory);for(let[k,v]of entries){let n=document.createElement('div');n.className='trend';let title=simpleTrendTitle(k);n.innerHTML=`<h3 title="${title}">${title}</h3>`;spark(v,n);n.insertAdjacentHTML('beforeend',`<div class="range">当前 ${v.at(-1)} · 已记录 ${v.length} 次</div><div class="item-help">${trendExplain(k)}</div>`);$('trends').appendChild(n)}if(!entries.length)$('trends').innerHTML='<div class="muted">点击下一步后，每个实际出现的数值都会显示“原名（简单中文）”。</div>'}
function drawBatch(s){$('batchImages').innerHTML='';for(let item of(s.batchImages||[])){let n=document.createElement('div');n.className='thumb';let c=document.createElement('canvas');c.width=28;c.height=28;let x=c.getContext('2d'),data=x.createImageData(28,28);item.pixels.forEach((v,i)=>{let q=Math.round(v*255);data.data[i*4]=q;data.data[i*4+1]=q;data.data[i*4+2]=q;data.data[i*4+3]=255});x.putImageData(data,0,0);n.appendChild(c);n.insertAdjacentHTML('beforeend',`<div>#${item.index} · 标签 ${item.label}</div>`);$('batchImages').appendChild(n)}if(!(s.batchImages||[]).length)$('batchImages').innerHTML='<span class="muted">点击下一步加载当前批次的 8 张图片。</span>'}
function drawVariableDetails(s){let rows=[];for(let[k,v]of Object.entries(s.variables||{}))rows.push([k,typeof v==='object'?JSON.stringify(v):v]);for(let[k,v]of Object.entries(s.gradients||{}))rows.push(['梯度 ‖'+k+'‖',v]);for(let[k,v]of Object.entries(s.updates||{}))rows.push(['参数变化 '+k,v]);$('variables').innerHTML='<table>'+rows.map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td><td class="explain">${explain(r[0])}</td></tr>`).join('')+'</table>'}
const baseRender=render;render=function(s){if(s.status==='ready'&&s.stepNumber===0){valueHistory={};seenStep=-1}if(s.file!==currentFile){currentFile=s.file;sourcePage=Math.floor((s.line-1)/pageSize)}baseRender(s);drawTrends(s);drawBatch(s);drawVariableDetails(s);$('position').textContent=`${s.file}:${s.line}`+(s.batch?`　第 ${s.batch}/8 批 · 已处理 ${(s.batch-1)*8}/64 张`:'')};
</script></body>""")


def run_server(port: int, real_data: bool):
    controller = Controller(real_data)
    sources = {filename: (config.PROJECT_DIR / filename).read_text(encoding="utf-8").splitlines()
               for filename in SOURCE_FILES if (config.PROJECT_DIR / filename).exists()}
    # 源码本身包含 </script>；嵌入页面脚本前必须转义，否则浏览器会提前结束 script 标签。
    sources_json = json.dumps(sources, ensure_ascii=False).replace("</", "<\\/")
    # UTF-8 BOM 可避免部分 Cursor 内置预览器把中文页面误判为其他编码。
    page = b"\xef\xbb\xbf" + PAGE.replace(
        "__SOURCES__", sources_json
    ).replace("__EPOCHS__", str(config.EPOCHS)).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, value):
            body = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]  # 查询参数仅用于刷新缓存，不参与路由匹配。
            if path == "/state": self.send_json(controller.state)
            elif path == "/":
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store, max-age=0")
                self.send_header("Content-Length", str(len(page))); self.end_headers(); self.wfile.write(page)
            else: self.send_error(404)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/next": self.send_json(controller.step())
            elif path == "/reset": controller.reset(); self.send_json(controller.state)
            else: self.send_error(404)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"单步调试页面：http://localhost:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fake-data", action="store_true", help="不用真实 MNIST，改用随机图片")
    options = parser.parse_args()
    run_server(options.port, not options.fake_data)
