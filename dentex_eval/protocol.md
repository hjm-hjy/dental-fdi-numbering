# DENTEX 消融评估协议（跑之前定死，2026-12-14）

数据：DENTEX quadrant_enumeration 子集（634 张，FDI 编号真值，CC BY-NC-SA 4.0）。
通过 HTTP Range 从 training_data.zip（10.9GB）只抽取所需文件，不整包下载。
排除：真值 FDI 有重复或标注数 >32 的图像（多生/混合牙列等，一对一指派定义不成立），
数量在报告中明示。
划分：eligible 图像以 seed=20261214 确定性打乱，前 150 张为先验集，
随后 300 张为评估集，其余不用。先验集与评估集严格隔离。

基座模型：Waheed007/dental-teeth-yolo26s-seg ONNX，输入 1024x512（与原 demo 一致），
per-class NMS IoU 0.45。所有方法共用同一批原始检测，只差后处理。

方法：
- a_raw: argmax 类别，conf>=0.25
- b_conf60: argmax，conf>=0.60
- c_top1: a 基础上每 FDI 号保留最高 conf
- d_arch: 牙弓先验+匈牙利（原 v3 超参不调：sigma_x=0.045, sigma_y=0.09, lambda=1,
  dummy 代价 -log(0.25)+3.5）；先验=先验集真值框每 FDI 号中位中心
- 诊断组 f_hung_nopos: 匈牙利一对一但 lambda=0（分离"一对一约束"与"位置先验"的贡献）
- 诊断组 e_arch_predprior: 先验改由先验集模型预测（conf>0.5）构建（复刻无真值先验的原始设定）

匹配：预测框与真值框匈牙利匹配（最大化 IoU），IoU>=0.5 记为匹配；
IoU>=0.3 作敏感性分析。
指标：重复编号率、含重复图像比例、匹配内编号准确率、正确编号召回（牙位图完整率）、
正确编号精确率/F1、32 牙位在位/缺失一致率。
分层：缺牙数 = 32 - 真值牙数，分 0 / 1-3 / >=4（注：含第三磨牙缺失）。
不确定性：按图像配对 bootstrap 2000 次，报告 d 与 c、d 与 a 的差值 95% CI。
