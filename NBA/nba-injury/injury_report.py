"""
NBA Injury Report Fetcher & Parser
Automatically downloads the latest NBA Injury Report PDF, parses it with pdfplumber,
and overwrites injuries_parsed.csv with clean rows (team, player, status, reason).

Install:
    pip install pdfplumber requests tzdata

Run:
    python injury_report.py
    python injury_report.py --debug
"""


import argparse
import csv
from datetime import datetime, timedelta
import re
from pathlib import Path
from zoneinfo import ZoneInfo
import requests

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

NBA_REF_BASE = "https://ak-static.cms.nba.com/referee/injury"

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
PARSED_CSV = BASE_DIR / "injuries_parsed.csv"

HEADERS = {"User-Agent": "Mozilla/5.0"}

PDF_NAME_RE = re.compile(
    r"Injury-Report_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)\.pdf",
    re.IGNORECASE,
)
MATCHUP_RE = re.compile(r"\b([A-Z]{2,3}@[A-Z]{2,3})\b")
GAME_DATE_RE = re.compile(r"\b(\d{2}/\d{2}/\d{4})\b")
TIME_ET_RE = re.compile(r"\b\d{1,2}:\d{2}\s*\(ET\)\b")
STATUS_RE = re.compile(
    r"^(Out|Questionable|Doubtful|Probable|Available)$",
    re.IGNORECASE,
)

TEAM_TO_TRICODE = {
    "atlantahawks": "ATL",
    "bostonceltics": "BOS",
    "brooklynnets": "BKN",
    "charlottehornets": "CHA",
    "chicagobulls": "CHI",
    "clevelandcavaliers": "CLE",
    "dallasmavericks": "DAL",
    "denvernuggets": "DEN",
    "detroitpistons": "DET",
    "goldenstatewarriors": "GSW",
    "houstonrockets": "HOU",
    "indianapacers": "IND",
    "laclippers": "LAC",
    "losangelesclippers": "LAC",
    "losangeleslakers": "LAL",
    "memphisgrizzlies": "MEM",
    "miamiheat": "MIA",
    "milwaukeebucks": "MIL",
    "minnesotatimberwolves": "MIN",
    "neworleanspelicans": "NOP",
    "newyorkknicks": "NYK",
    "oklahomacitythunder": "OKC",
    "orlandomagic": "ORL",
    "philadelphia76ers": "PHI",
    "phoenixsuns": "PHX",
    "portlandtrailblazers": "POR",
    "sacramentokings": "SAC",
    "sanantoniospurs": "SAS",
    "torontoraptors": "TOR",
    "utahjazz": "UTA",
    "washingtonwizards": "WAS",
}


def _compact_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def normalize_team(raw_team: str) -> str:
    cleaned = raw_team.strip()
    if not cleaned:
        return ""
    upper = cleaned.upper()
    if upper in TEAM_TO_TRICODE.values():
        return upper
    return TEAM_TO_TRICODE.get(_compact_key(cleaned), "")


def split_camel_and_suffix(part: str) -> str:
    # Split e.g. "ButlerIII" -> "Butler III", "De'Anthony" stays intact
    part = re.sub(r"([a-z])([A-Z])", r"\1 \2", part)
    part = re.sub(r"([A-Za-z])(III|II|IV|Jr\.?|Sr\.?)$", r"\1 \2", part)
    return " ".join(part.split())


def normalize_player_name(raw_player: str) -> str | None:
    cleaned = "".join(raw_player.split()).strip(" |")
    if "," not in cleaned:
        return None
    last_raw, first_raw = cleaned.split(",", 1)
    last = split_camel_and_suffix(last_raw)
    first = split_camel_and_suffix(first_raw)
    if not first or not last:
        return None
    full = f"{first} {last}"
    low = full.lower()
    if any(bad in low for bad in ("injury/illness", "gleague", "onassignment", "two-way", "notwithteam")):
        return None
    return full


def clean_reason_text(raw_reason: str) -> str:
    s = "".join(raw_reason.split()).strip(" -|")
    s = GAME_DATE_RE.sub("", s)
    s = TIME_ET_RE.sub("", s)
    s = MATCHUP_RE.sub("", s)
    # Restore readable spacing around hyphens, slashes, and camelCase
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = s.replace("-", " - ").replace("/", " / ")
    return " ".join(s.split()).strip(" -|")


def parse_report_sort_key(name: str) -> tuple[str, int]:
    m = PDF_NAME_RE.search(name)
    if not m:
        return ("0000-00-00", 0)
    date_s, hh, mm, ap = m.groups()
    hour = int(hh) % 12 + (12 if ap.upper() == "PM" else 0)
    return (date_s, hour * 60 + int(mm))


def find_latest_report_url() -> str | None:
    # A new report is published every 15 minutes, so go back from the current time
    now = datetime.now(ZoneInfo("America/New_York"))
    slot = now.replace(minute=now.minute // 15 * 15)
    for _ in range(4 * 24):
        url = f"{NBA_REF_BASE}/Injury-Report_{slot.strftime('%Y-%m-%d_%I_%M%p')}.pdf"
        try:
            if requests.head(url, headers=HEADERS, timeout=3).status_code == 200:
                return url
        except requests.RequestException:
            pass
        slot -= timedelta(minutes=15)
    return None


def download_pdf(url: str, out_dir: Path = REPORTS_DIR) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / url.split("/")[-1].split("?")[0]
    try:
        resp = requests.get(url, headers=HEADERS, timeout=25)
        resp.raise_for_status()
        if not resp.content.startswith(b"%PDF"):
            return None
        target.write_bytes(resp.content)
        return target
    except requests.RequestException:
        return None


def find_local_pdf(reports_dir: Path = REPORTS_DIR) -> Path | None:
    if not reports_dir.exists():
        return None
    pdfs = list(reports_dir.glob("*.pdf"))
    if not pdfs:
        return None
    return max(pdfs, key=lambda p: (parse_report_sort_key(p.name), p.stat().st_mtime))


def _detect_column_edges(words: list[dict]) -> dict[str, tuple[float, float]]:
    header_map = {
        "date": {"gamedate"},
        "time": {"gametime"},
        "matchup": {"matchup"},
        "team": {"team"},
        "player": {"playername"},
        "status": {"currentstatus"},
        "reason": {"reason"},
    }
    defaults = {
        "date": 23.0,
        "time": 119.0,
        "matchup": 200.0,
        "team": 264.0,
        "player": 425.0,
        "status": 585.0,
        "reason": 666.0,
    }
    ordered = ["date", "time", "matchup", "team", "player", "status", "reason"]

    found_x: dict[str, float] = {}
    for key in ordered:
        targets = header_map[key]
        matches = [w for w in words if _compact_key(w["text"]) in targets]
        if matches:
            found_x[key] = min(w["x0"] for w in matches)

    starts = [found_x.get(k, defaults[k]) for k in ordered]
    edges: dict[str, tuple[float, float]] = {}
    for i, key in enumerate(ordered):
        low = -1.0 if i == 0 else (starts[i - 1] + starts[i]) / 2.0
        high = 99999.0 if i == len(ordered) - 1 else (starts[i] + starts[i + 1]) / 2.0
        edges[key] = (low, high)
    return edges


def _bucket_for_x(x0: float, edges: dict[str, tuple[float, float]]) -> str:
    for col, (low, high) in edges.items():
        if low <= x0 < high:
            return col
    return "reason"


def debug_first_page(pdf_path: Path) -> None:
    if pdfplumber is None:
        print("pdfplumber not installed.")
        return
    with pdfplumber.open(str(pdf_path)) as pdf:
        page = pdf.pages[0]
        words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
        print(f"Page 1 words: {len(words)} | edges: {_detect_column_edges(words)}")
        for w in words[:30]:
            print(f"{w['x0']:6.1f}  {w['top']:6.1f}  {w['text']!r}")


def parse_injury_pdf(pdf_path: Path) -> list[dict[str, str]]:
    if pdfplumber is None:
        raise RuntimeError("pdfplumber is required. Run: pip install pdfplumber")

    rows: list[dict[str, str]] = []
    current_matchup = ""
    current_team = ""

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
            if not words:
                continue

            edges = _detect_column_edges(words)

            # Group words into visual rows (~7pt line height in NBA PDFs)
            lines: list[list[dict]] = []
            for w in sorted(words, key=lambda d: (round(d["top"], 1), d["x0"])):
                if not lines or abs(w["top"] - lines[-1][0]["top"]) > 4.0:
                    lines.append([w])
                else:
                    lines[-1].append(w)

            entries: list[dict] = []
            reason_fragments: list[tuple[float, str]] = []

            for line_words in lines:
                line_words.sort(key=lambda d: d["x0"])
                buckets = {k: [] for k in ("date", "time", "matchup", "team", "player", "status", "reason")}
                for w in line_words:
                    buckets[_bucket_for_x(w["x0"], edges)].append(w["text"])

                full_compact = _compact_key("".join(w["text"] for w in line_words))
                if (
                    not full_compact
                    or full_compact.startswith("injuryreport")
                    or re.match(r"^page\d+of\d+$", full_compact)
                    or ("gamedate" in full_compact and "playername" in full_compact)
                ):
                    continue

                matchup_txt = "".join(buckets["matchup"]).strip()
                m_matchup = MATCHUP_RE.search(matchup_txt)
                if m_matchup and m_matchup.group(1) != current_matchup:
                    current_matchup = m_matchup.group(1)
                    current_team = ""

                team_txt = "".join(buckets["team"]).strip()
                team_code = normalize_team(team_txt)
                if team_code:
                    current_team = team_code

                if "NOTYETSUBMITTED" in full_compact.upper():
                    continue

                player_txt = "".join(buckets["player"]).strip()
                status_txt = "".join(buckets["status"]).strip()
                reason_txt = "".join(buckets["reason"]).strip()

                top_y = float(line_words[0]["top"])
                if reason_txt:
                    reason_fragments.append((top_y, reason_txt))

                player_norm = normalize_player_name(player_txt) if player_txt else None
                status_match = STATUS_RE.match(status_txt)

                if player_norm and status_match:
                    entries.append({
                        "top": top_y,
                        "team": current_team or "UNK",
                        "player": player_norm,
                        "status": status_match.group(1).upper(),
                        "reason_parts": [],
                    })

            # Attach reason fragments to the closest entry by vertical position
            for ry, rtxt in reason_fragments:
                if not entries:
                    continue
                nearest = min(entries, key=lambda e: abs(e["top"] - ry))
                if abs(nearest["top"] - ry) <= 16.0:
                    nearest["reason_parts"].append((ry, rtxt))

            for e in entries:
                parts = [txt for _, txt in sorted(e["reason_parts"], key=lambda x: x[0])]
                reason_clean = clean_reason_text("".join(parts))
                rows.append({
                    "team": e["team"],
                    "player": e["player"],
                    "status": e["status"],
                    "reason": reason_clean,
                })

    dedup: dict[tuple[str, str], dict[str, str]] = {}
    for r in rows:
        key = (r["team"], r["player"])
        prev = dedup.get(key)
        if prev is None or len(r["reason"]) > len(prev["reason"]):
            dedup[key] = r

    result = list(dedup.values())
    result.sort(key=lambda r: (r["team"], r["player"]))
    return result


def write_clean_csv(rows: list[dict[str, str]], pdf_path: Path, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        f.write(f"# Updated: {updated_at} | Source: {pdf_path.name}\n")
        writer = csv.DictWriter(f, fieldnames=["team", "player", "status", "reason"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA Injury Report Fetcher & Parser")
    parser.add_argument("--debug", action="store_true", help="Print first page word coordinates and edges")
    args = parser.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    url = find_latest_report_url()
    pdf_path = download_pdf(url, REPORTS_DIR) if url else None
    if pdf_path is None:
        pdf_path = find_local_pdf(REPORTS_DIR)

    if pdf_path is None:
        print("No PDF found.")
        return

    if args.debug:
        debug_first_page(pdf_path)

    try:
        rows = parse_injury_pdf(pdf_path)
    except RuntimeError as exc:
        print(f"{exc}")
        return

    write_clean_csv(rows, pdf_path, PARSED_CSV)
    print(f"{pdf_path.name}: {len(rows)} rows saved to {PARSED_CSV.name}")


if __name__ == "__main__":
    main()
