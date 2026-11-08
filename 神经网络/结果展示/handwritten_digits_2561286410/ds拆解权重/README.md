# 呈现目录说明

本目录是 256-128-64-10 手写数字分类器的隐藏层解读结果。

## 文件

- <code>隐藏层单元解读.html</code>：主报告，自包含图片。打开后可用搜索框查 L0-112、L1-24、数字 4、死单元 等；含逐节点说明、按数字族归纳、主要权重路径、colorbar。
- <code>隐藏层单元指标.csv</code>：202 行逐节点指标。含激活率、ANOVA F、组原型相关、top-5 原始权重/功能模板像素、index_desc 逐项说明。UTF-8-SIG，Excel 可直接打开。
- <code>隐藏层单元解读.md</code>：一页纸摘要。
- <code>latex版/隐藏层单元解读.tex</code>：XeLaTeX 源码。
- <code>latex版/隐藏层单元解读.pdf</code>：已编译的 A4 版本（30 页，含逐项长表与 colorbar）。
- <code>latex版/figures/</code>：LaTeX 使用的图片与 192 张逐节点功能模板缩略图。
- <code>figures/</code>：HTML/报告使用的组原型、类模板、atlas、colorbar。

## 重新编译 LaTeX

在 <code>呈现/latex版</code> 目录下运行两次：

<pre><code>xelatex -interaction=nonstopmode -halt-on-error 隐藏层单元解读.tex
xelatex -interaction=nonstopmode -halt-on-error 隐藏层单元解读.tex</code></pre>

需要 TeX Live（含 ctex、xecjk、longtable、booktabs、graphicx、enumitem、fancyhdr）。

## 目录约定

- <code>材料/</code>：输入（权重 txt、transform.py、完整训练工程 c-neural-network）。
- <code>分析/</code>：中间缓存、分析脚本、数据 npz。
- <code>呈现/</code>：最终 HTML、CSV、MD、LaTeX/PDF 和 figures。

## 一句话结论

这是一个 10 类手写数字分类器：输入是 16×16 灰度图，预处理把白底黑字反色为 (255-pixel)/255，所以模型看到的是黑底白字、写有一个数字的图片；输出是 0–9 的 softmax。内部 L0 是局部部件，L1 是整体模板，L2 汇总为类别证据。
