"""Check tracked Markdown targets and parse the committed HTML reports."""

from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
INLINE = re.compile(r'!?\[[^\]\n]*\]\(\s*(?:<([^>\n]+)>|([^\s()]+))')
REFERENCE = re.compile(r'^\s{0,3}\[[^\]\n]+\]:\s*(?:<([^>\n]+)>|([^\s()]+))', re.MULTILINE)
VOID = frozenset("area base br col embed hr img input link meta param source track wbr".split())


def markdown_links(text):
    body = re.sub(r"^```[^\n]*\n.*?^```[^\n]*", "", text, flags=re.MULTILINE | re.DOTALL)
    for pattern in (INLINE, REFERENCE):
        for bracketed, bare in pattern.findall(body):
            yield bracketed or bare


def relative_target(root, source, address):
    url = urlsplit(address)
    if url.scheme or url.netloc or not url.path:
        return None
    return (source.parent / unquote(url.path)).resolve().relative_to(root).as_posix()


class ReportParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.errors = []
        self.links = []
        self.doctype = False

    def handle_decl(self, decl):
        self.doctype |= decl.lower() == "doctype html"

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            self.stack.append(tag)
        self.links.extend(value for name, value in attrs if name in {"href", "src", "poster"} and value)

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if self.stack and self.stack[-1] == tag:
            self.stack.pop()
        else:
            self.errors.append(f"line {self.getpos()[0]}: unexpected closing tag </{tag}>")

    def finish(self):
        self.close()
        if self.stack:
            self.errors.append(f"unclosed tags: {', '.join(self.stack)}")
        if not self.doctype:
            self.errors.append("expected an HTML doctype")


def check_links(root=ROOT):
    root = root.resolve()
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode("utf-8")
    tracked = set(files.split("\0"))
    errors = []

    def check(source, links):
        for address in links:
            try:
                target = relative_target(root, source, address)
            except ValueError:
                errors.append(f"{source.relative_to(root)}: invalid or out-of-repository link {address!r}")
                continue
            if target is not None and (target not in tracked or not (root / target).is_file()):
                errors.append(f"{source.relative_to(root)}: {address!r} is not a tracked file")

    for name in ("README.md", "RELEASE_VERIFICATION.md"):
        path = root / name
        check(path, markdown_links(path.read_text(encoding="utf-8")))

    reports = sorted(name for name in tracked if name.endswith(".html") and (
        name.startswith("examples/") or name == "liquiditymap-ai/results/strategy_lab/report.html"
    ))
    for name in reports:
        path = root / name
        parser = ReportParser()
        parser.feed(path.read_text(encoding="utf-8"))
        parser.finish()
        errors.extend(f"{name}: {message}" for message in parser.errors)
        check(path, parser.links)
    return errors


if __name__ == "__main__":
    failures = check_links()
    if failures:
        raise SystemExit("\n".join(failures))
    print("Markdown targets and parsed HTML report assets are tracked and present.")
