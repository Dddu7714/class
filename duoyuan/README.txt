LaTeX 编译说明
================

主文件：多元统计报告_杜靖怡.tex
图片目录：figures/

推荐使用 XeLaTeX 编译：
  xelatex 多元统计报告_杜靖怡.tex
  xelatex 多元统计报告_杜靖怡.tex

说明：
1. 已按中文论文/课程报告排版习惯设置 ctexart、正文五号、1.5 倍行距、节标题加黑等。
2. Word 中的图表已放入 figures/ 目录。
3. Word 中大量公式原本以图片对象存在，已尽量转换为 LaTeX 公式或可编译图片；仍可在 .tex 中继续手动调整。
4. 若本机装有 Times New Roman，可将 tex 中的 \setmainfont{Tinos} 改为 \setmainfont{Times New Roman}。
