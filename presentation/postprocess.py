"""Style chart series that pptxgenjs can only style all together.

    python3 postprocess.py CLIP_presentation.pptx

- Drops empty data points (pptxgenjs writes missing values as <c:v></c:v>).
- Series named "iSogCLR...": markers only, orange diamonds.
- Series named "AdamW...": gray dashed reference line, no markers, no data labels.
The file is rewritten in place.
"""
import re
import shutil
import sys
import tempfile
import zipfile

NO_LINE = '<c:spPr><a:ln><a:noFill/></a:ln></c:spPr>'
DIAMOND = ('<c:marker><c:symbol val="diamond"/><c:size val="11"/><c:spPr>'
           '<a:solidFill><a:srgbClr val="F47230"/></a:solidFill>'
           '<a:ln w="19050"><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill></a:ln>'
           '</c:spPr></c:marker>')
REF_LINE = ('<c:spPr><a:ln w="22225" cap="rnd"><a:solidFill><a:srgbClr val="9C9C9C"/></a:solidFill>'
            '<a:prstDash val="dash"/></a:ln></c:spPr>')
NO_MARKER = '<c:marker><c:symbol val="none"/></c:marker>'
NO_LABELS = '<c:dLbls><c:delete val="1"/></c:dLbls>'


def first(pattern, text):
    return re.search(pattern, text, re.S)


def style_series(ser):
    name_match = first(r'<c:tx>.*?<c:v>(.*?)</c:v>.*?</c:tx>', ser)
    name = name_match.group(1) if name_match else ""
    if name.startswith("iSogCLR"):
        ser = re.sub(r'<c:spPr>.*?</c:spPr>', NO_LINE, ser, count=1, flags=re.S)
        ser = re.sub(r'<c:marker>.*?</c:marker>', DIAMOND, ser, count=1, flags=re.S)
    elif name.startswith("AdamW"):
        ser = re.sub(r'<c:spPr>.*?</c:spPr>', REF_LINE, ser, count=1, flags=re.S)
        ser = re.sub(r'<c:marker>.*?</c:marker>', NO_MARKER, ser, count=1, flags=re.S)
        if '<c:dLbls>' in ser:
            ser = re.sub(r'<c:dLbls>.*?</c:dLbls>', NO_LABELS, ser, count=1, flags=re.S)
        else:
            ser = ser.replace('<c:cat>', NO_LABELS + '<c:cat>', 1)
    return ser


def fix_chart(xml):
    xml = re.sub(r'<c:pt idx="\d+"><c:v></c:v></c:pt>', '', xml)
    if '<c:scatterChart>' in xml:  # pptxgenjs gives the x axis the y axis's number format
        xml = re.sub(r'(<c:axPos val="b"/>(?:(?!</c:valAx>).)*?)<c:numFmt [^>]*/>',
                     r'\1<c:numFmt formatCode="0.00" sourceLinked="0"/>', xml, count=1, flags=re.S)
    return re.sub(r'<c:ser>.*?</c:ser>', lambda m: style_series(m.group(0)), xml, flags=re.S)


def main(path):
    with tempfile.NamedTemporaryFile(suffix=".pptx", delete=False) as tmp:
        tmp_path = tmp.name
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if re.fullmatch(r'ppt/charts/chart\d+\.xml', item.filename):
                data = fix_chart(data.decode("utf-8")).encode("utf-8")
            dst.writestr(item, data)
    shutil.move(tmp_path, path)
    print("styled", path)


if __name__ == "__main__":
    main(sys.argv[1])
