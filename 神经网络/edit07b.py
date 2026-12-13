# -*- coding: utf-8 -*-
p = r"sc/main/07_monkey_orange_3d/main.c"
s = open(p, encoding="utf-8").read()
s = s.replace("训练策略(网络, 100, 24", "训练策略(网络, 300, 24")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
