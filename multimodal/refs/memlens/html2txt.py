"""arXiv HTML → 纯文本（表格按行展开为 a | b | c），便于 grep。

用法: python html2txt.py <in.html> <out.txt>
"""
import re
import sys

from lxml import html as LH

doc = LH.parse(sys.argv[1])
root = doc.getroot()
for bad in root.xpath("//script|//style|//nav|//header|//footer|//button"):
    bad.drop_tree()

# 去掉 MathML 的注解重复：保留 annotation 文本
for m in root.xpath("//*[local-name()='math']"):
    tex = m.xpath(".//*[local-name()='annotation']")

    def txt(m):
        return (tex[0].text or "") if tex else (m.text_content() or "")
    new = m.makeelement("span", {})
    new.text = " " + txt(m) + " "
    new.tail = m.tail  # 保留 math 元素后面的尾随文本
    m.getparent().replace(m, new)

out_lines = []


def walk(el, depth=0):
    tag = el.tag if isinstance(el.tag, str) else ""
    tag = tag.split("}")[-1]
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6", "p", "figcaption", "li", "div"):
        cls = el.get("class") or ""
        if tag == "table" or (tag == "div" and ("ltx_table" in cls or "ltx_tabular" in cls or "ltx_equation" in cls)):
            pass
    if tag == "table" or (tag == "div" and "ltx_tabular" in (el.get("class") or "")):
        for tr in el.xpath(".//tr"):
            cells = [re.sub(r"\s+", " ", td.text_content()).strip() for td in tr.xpath("./td|./th")]
            out_lines.append("T| " + " | ".join(cells))
        out_lines.append("")
        return
    if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
        t = re.sub(r"\s+", " ", el.text_content()).strip()
        if t:
            out_lines.append("\n## " + t)
        return
    if tag == "p" or tag == "figcaption":
        # 段落里若内嵌表格，先递归
        if el.xpath(".//table|.//div[contains(@class,'ltx_tabular')]"):
            for ch in el:
                walk(ch, depth + 1)
            return
        t = re.sub(r"\s+", " ", el.text_content()).strip()
        if t:
            out_lines.append(t)
        return
    if tag == "li":
        t = re.sub(r"\s+", " ", el.text_content()).strip()
        if t and not el.xpath(".//table"):
            out_lines.append("  - " + t)
            return
    for ch in el:
        walk(ch, depth + 1)


body = root.xpath("//*[@id='content']") or root.xpath("//body")
walk(body[0])
text = "\n".join(out_lines)
text = re.sub(r"\n{3,}", "\n\n", text)
open(sys.argv[2], "w", encoding="utf-8").write(text)
print("chars", len(text), "lines", text.count("\n"))
