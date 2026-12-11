
from pathlib import Path
from urllib.request import urlopen, urlretrieve
from urllib.parse import urljoin, urlparse
from html.parser import HTMLParser
import re

URL = "https://fenix.ur.edu.pl/~mkepski/ds/uf.html"
ROOT = Path(__file__).resolve().parent / "data" / "URFD"

ROOT.mkdir(parents=True, exist_ok=True)


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(urljoin(URL, href))


with urlopen(URL, timeout=60) as response:
    html = response.read().decode("utf-8", errors="replace")

parser = LinkParser()
parser.feed(html)

files = {}

for link in parser.links:
    name = Path(urlparse(link).path).name

    if re.fullmatch(
        r"(fall|adl)-\d+-cam0-rgb\.zip", name
    ):
        files[name] = link

    elif re.fullmatch(
        r"(fall|adl)-\d+-data\.csv", name
    ):
        files[name] = link

    elif name in (
        "urfall-cam0-falls.csv",
        "urfall-cam0-adls.csv"
    ):
        files[name] = link

print(f"找到 {len(files)} 個檔案")
failed = []

for i, (name, link) in enumerate(sorted(files.items()), 1):

    if name.startswith("urfall"):
        folder = ROOT / "labels"
    elif name.startswith("fall-"):
        folder = ROOT / "Fall"
    else:
        folder = ROOT / "ADL"

    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    temp = folder / (name + ".part")

    if target.exists() and target.stat().st_size > 0:
        print(f"[{i}/{len(files)}] 已存在：{name}")
        continue

    print(f"[{i}/{len(files)}] 下載：{name}")

    try:
        urlretrieve(link, temp)
        temp.replace(target)
    except Exception as e:
        failed.append(name)
        print(f"下載失敗：{e}")

print("下載流程結束")
print("儲存位置：", ROOT)
print("失敗檔案：", failed)
