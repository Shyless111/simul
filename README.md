# Is the Context Enough? 匿名项目页

纯静态论文项目页，无构建步骤，无第三方依赖、字体、跟踪脚本或远程素材。页面使用英文，作者统一为 Anonymous Authors。

## 本地查看

在本目录运行：

```bash
python -m http.server 8080 --bind 127.0.0.1
```

打开 http://127.0.0.1:8080 。也可直接打开 index.html；图表交互无需请求接口。

## 使用 Anonymous GitHub 发布

入口：https://anonymous.4open.science/anonymize

该服务从 GitHub 源仓库生成匿名镜像，不能直接上传本地 ZIP 作为新镜像。作者需要在服务内登录 GitHub 并授权源仓库访问；审稿人访问匿名链接，无需登录。

1. 准备一个只包含本目录内容的独立 GitHub 仓库，保留 `assets/` 层级，根目录直接包含 `index.html`、`style.css`、`page.js`、`assets/` 和 `.nojekyll`。不要上传上级研究仓库、实验日志、权重或 Git 历史。
2. 在源仓库 Settings → Pages 中启用 GitHub Pages，使用 Deploy from a branch，分支 main，路径 / (root)。当前服务的网页开关要求源仓库已经启用 Pages，并且匿名化分支与 Pages 来源分支一致。
3. 打开上方入口并登录，粘贴源仓库地址，继续配置匿名化。
4. 添加需要隐藏的姓名、单位、邮箱、个人用户名等 terms；服务也会处理源仓库 owner 和仓库名。不要使用 `assets`、`style` 等页面通用文件名作为仓库名或自定义替换词，替换可能影响文件路径或脚本行为。
5. 勾选 **GitHub Pages** 网页功能，并允许展示本页所需的图像资源。不要只生成文件浏览页面。
6. 过期日期覆盖完整审稿期；过期行为选 **Remove content**，不要选 **Redirect to GitHub**，后者会公开源仓库身份。是否可选永久有效及收费以当前界面为准。
7. 创建后等待准备完成。文件浏览链接形如 `https://anonymous.4open.science/r/<匿名ID>/`；网页链接形如 `https://anonymous.4open.science/w/<匿名ID>/`，项目页应分享后者。
8. 用未登录窗口打开生成的网页链接，检查标题、样式、流程图、阈值滑块、CSV 结果链接及是否出现作者信息。以服务实际返回的网址为准，不要分享原 GitHub Pages 地址。

不必专门创建匿名 GitHub 账号，但匿名代理不会使公开的源仓库或原 GitHub Pages 从互联网上消失。若源仓库本身已公开，仍可被独立搜索到。

当前尚未登录该服务或创建匿名镜像；需要源仓库地址及作者在网页内完成的登录授权。不要通过聊天发送密码、访问令牌或浏览器 Cookie。

核对依据：

- 服务 FAQ：https://anonymous.4open.science/faq
- 网页开关的实现：https://github.com/tdurieux/anonymous_github/blob/main/public/partials/anonymize.htm
- 网页路由与来源分支要求：https://github.com/tdurieux/anonymous_github/blob/main/src/server/routes/webview.ts
- 自动化限制（首次创建需要已登录的网页操作）：https://anonymous.4open.science/llms.txt

## 内容和结果

- `code/` 包含 Brier V2 训练源码、共享推理/底座/数据加载依赖、MLP 评测入口、测试与运行说明；首页 Code 链接指向匿名源码浏览器。

- 当前按 Brier V2 + MLP 方法编写，标题为描述性工作标题，没有擅自扩写 BRIER 缩略词。
- 图表包含 epoch 4 的全部 48 个已记录阈值；滑块只选择实测点，不插值、不平滑、不筛选 Pareto 前沿。
- `assets/results.csv` 包含全部 96 条已记录结果，保留原始精度，仅包含数值和评测字段。`assets/results.js` 是对应的 epoch 4 数据。
- 保留测试集参与底座选模和后续策略分析、单随机种子等实验限制。历史对照协议未完全匹配，因此页面不声称严格消融、SOTA 或统计显著性。
- 流程中的姿态序列是示意图，不是实际视频样本或运行轨迹。
- 未提供论文 PDF、视频或代码链接，因此页面没有伪造下载按钮。补充材料前需要检查 PDF 作者元数据、视频字幕和嵌入链接。

## 设计参考

参考布局与信息组织，自行编写 HTML、CSS、JS 和 SVG，没有复制模板源代码或素材：

- Nerfies：https://github.com/nerfies/nerfies.github.io
- Academic Project Page Template：https://github.com/eliahuhorwitz/Academic-project-page-template

后续修改主要在 index.html（文案）、style.css（样式）、page.js（实测点选择）。没有框架或构建配置。

## 论文图表

首页采用所提供的匿名论文标题和完整摘要。`assets/paper/` 收录论文中的动机图、三阶段方法图、表1原图与逐项转录CSV，以及明确标为草稿的其他图。所有图片只保留像素，不包含PDF作者元数据或本地路径。

结果区直接展示表1截图，点击可查看原尺寸。CSV保留原稿的缺项和重复数值。图3的语言对标签与SLT数据集不一致，因此放在草稿折叠区；图5–7使用同一嵌入图，仅展示一次；图4只有图注，未生成示意结果。原有96条阈值扫描数据作为独立实现记录保留，与论文表格分开说明。未上传整份PDF，也未修改论文原文件。

## 视频案例

首页的八个 MP4 来自 PHOENIX2014T 发布的测试集图像帧，按原始 25 FPS 编码。视频旁显示数据集参考译文，下面的文本框按推理记录的出字时刻显示增量译文。Brier V2 MLP 使用 CSL-Daily 训练的权重，迁移到 PHOENIX2014T 的前缀适配翻译器，采用 α=0.045 和每步 10 帧。展开 Emission timing 可以查看每次出字的时间，增量译文保留原模型的输出。

视频源与署名见 [RWTH-PHOENIX-Weather 2014 T](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/)，Camgöz 等，CVPR 2018。发布帧重新编码，视频使用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。
