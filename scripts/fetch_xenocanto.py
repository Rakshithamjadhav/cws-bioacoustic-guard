#!/usr/bin/env python3
"""Download Xeno-canto reference recordings for the CWS species list and log provenance + licences.

Uses the Xeno-canto **API v3** (v2 was switched off on 10 Oct 2025). v3 needs a personal API key
(register + verify email at xeno-canto.org, then copy it from https://xeno-canto.org/account) and at
least one search tag in every query. Standard library only: no pip install needed.

    export XENO_CANTO_API_KEY=...            # or put it in .env (see .env.example)
    python scripts/fetch_xenocanto.py --dry-run                      # scout: how many recordings exist?
    python scripts/fetch_xenocanto.py --max-per-species 40           # download birds
    python scripts/fetch_xenocanto.py --group bats --dry-run         # check how scarce bat data is

Design notes
  * Every kept file gets one row in data/dataset_manifest.csv (id, recordist, licence, source URL,
    sha256, ...) plus a ready-to-paste attribution string. Re-running resumes; nothing is re-downloaded.
  * ND (no-derivatives) licences are excluded by default. Spectrogram/feature extraction for model training
    is a grey area under ND, so we stay conservative. NC licences are kept but flagged: they forbid
    commercial use, which matters if CWS ever wants to redistribute a trained model commercially.
  * Selection rotates across recordists so no single recordist's gear/site dominates a species.
  * The API key is never printed or written to the report.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_BASE_URL = "https://xeno-canto.org/api/3/recordings"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ALLOWED = ("BY", "BY-SA", "BY-NC", "BY-NC-SA", "CC0")
LICENSE_RE = re.compile(r"licenses/(by(?:-nc)?(?:-nd|-sa)?)/(\d(?:\.\d)?)", re.I)

MANIFEST_FIELDS = [
    "xc_id", "scientific_name", "english_name", "group", "recordist", "country", "locality",
    "latitude", "longitude", "sound_type", "quality", "length_s", "date", "time",
    "license_code", "license_url", "non_commercial", "no_derivatives", "share_alike",
    "attribution", "source_url", "audio_url", "local_path", "sha256", "bytes", "downloaded_at_utc",
]


class FetchError(RuntimeError):
    pass


class AuthError(FetchError):
    pass


# ----------------------------------------------------------------------------- helpers
def redact(text: str, key: str) -> str:
    return text.replace(key, "***") if key else text


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def normalize_url(url: str, scheme: str = "https") -> str:
    """Xeno-canto returns protocol-relative ('//...') URLs; make them absolute."""
    if not url:
        return ""
    if url.startswith("//"):
        return f"{scheme}:{url}"
    if url.startswith("http://") and "xeno-canto.org" in url:
        return "https://" + url[len("http://"):]
    return url


def parse_license(lic_url: str) -> dict:
    """'//creativecommons.org/licenses/by-nc-sa/4.0/' -> code 'BY-NC-SA' plus flags."""
    m = LICENSE_RE.search(lic_url or "")
    if m:
        base = m.group(1).upper()
        return dict(base=base, code=f"CC-{base}-{m.group(2)}", nc="NC" in base, nd="ND" in base, sa="SA" in base)
    if "publicdomain" in (lic_url or "").lower() or "zero" in (lic_url or "").lower():
        return dict(base="CC0", code="CC0", nc=False, nd=False, sa=False)
    return dict(base="UNKNOWN", code="UNKNOWN", nc=True, nd=True, sa=False)   # unknown => most restrictive


def length_seconds(text) -> float:
    """'0:24' -> 24, '1:02:03' -> 3723. Returns 0 if unparseable."""
    try:
        parts = [float(p) for p in str(text).split(":")]
    except ValueError:
        return 0.0
    secs = 0.0
    for p in parts:
        secs = secs * 60 + p
    return secs


def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return ""


def load_dotenv(path: Path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


# ----------------------------------------------------------------------------- HTTP
def http_get(url, headers, timeout=60, retries=4, backoff=2.0, sleep=time.sleep, key=""):
    """GET with retry on 429/5xx (honours Retry-After). Raises AuthError on 401/403."""
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise AuthError(f"HTTP {e.code} from server: check your API key / that the email is verified "
                                f"and that a descriptive User-Agent is set ({redact(url, key)})") from None
            last = f"HTTP {e.code}"
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                try:
                    wait = float(e.headers.get("Retry-After"))
                except (TypeError, ValueError):
                    wait = backoff * 2 ** attempt
                sleep(wait)
                continue
            raise FetchError(f"{last} for {redact(url, key)}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = str(e)
            if attempt < retries:
                sleep(backoff * 2 ** attempt)
                continue
    raise FetchError(f"network error after {retries + 1} attempts: {redact(str(last), key)}")


# ----------------------------------------------------------------------------- search
def build_query(fragment: str, quality: str, country: str) -> str:
    parts = [fragment.strip()]
    if quality:
        parts.append(f"q:{quality}")
    if country:
        parts.append(f'cnt:"{country}"' if " " in country else f"cnt:{country}")
    return " ".join(parts)


def search(base_url, key, query, per_page, headers, delay, cap=None, sleep=time.sleep):
    """Return (recordings, numRecordings_reported). Follows pagination; stops early at `cap`."""
    out, page, total = [], 1, 0
    while True:
        params = urllib.parse.urlencode({"query": query, "key": key, "per_page": per_page, "page": page})
        data = json.loads(http_get(f"{base_url}?{params}", headers, key=key, sleep=sleep))
        if isinstance(data, dict) and data.get("error"):
            raise FetchError(f"API error: {data.get('error')} {data.get('message', '')}".strip())
        out.extend(data.get("recordings", []))
        total = int(data.get("numRecordings", len(out)) or 0)
        num_pages = int(data.get("numPages", 1) or 1)
        if page >= num_pages or (cap and len(out) >= cap):
            return out, total
        page += 1
        sleep(delay)


def select_recordings(recs, allowed, min_len_s, cap):
    """Filter by licence + length, then pick up to `cap`, rotating across recordists."""
    kept, dropped = [], {"license": 0, "too_short": 0}
    for r in recs:
        if parse_license(r.get("lic", ""))["base"] not in allowed:
            dropped["license"] += 1
        elif length_seconds(r.get("length", "")) < min_len_s:
            dropped["too_short"] += 1
        else:
            kept.append(r)
    by_rec = {}
    for r in kept:
        by_rec.setdefault(r.get("rec", "?"), []).append(r)
    picked, queues = [], list(by_rec.values())
    while queues and len(picked) < cap:
        for q in list(queues):
            picked.append(q.pop(0))
            if not q:
                queues.remove(q)
            if len(picked) >= cap:
                break
    return picked, dropped


# ----------------------------------------------------------------------------- manifest
def read_manifest(path: Path) -> dict:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {row["xc_id"]: row for row in csv.DictReader(f)}


def append_manifest(path: Path, row: dict):
    new = not path.exists() or path.stat().st_size == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})


def manifest_row(rec, sp, local_path, sha, nbytes, scheme):
    lic = parse_license(rec.get("lic", ""))
    xc_id = str(rec.get("id"))
    source_url = normalize_url(rec.get("url") or f"//xeno-canto.org/{xc_id}", "https")   # provenance links are always canonical https
    name = f"{rec.get('gen', '')} {rec.get('sp', '')}".strip() or sp["scientific_name"]
    lic_url = normalize_url(rec.get("lic", ""), "https")
    return dict(
        xc_id=xc_id, scientific_name=name, english_name=rec.get("en", ""), group=sp["group"],
        recordist=rec.get("rec", ""), country=rec.get("cnt", ""), locality=rec.get("loc", ""),
        latitude=to_float(rec.get("lat")), longitude=to_float(rec.get("lng", rec.get("lon"))),
        sound_type=rec.get("type", ""), quality=rec.get("q", ""), length_s=length_seconds(rec.get("length", "")),
        date=rec.get("date", ""), time=rec.get("time", ""), license_code=lic["code"], license_url=lic_url,
        non_commercial=lic["nc"], no_derivatives=lic["nd"], share_alike=lic["sa"],
        attribution=f"{rec.get('rec', 'Unknown recordist')}, XC{xc_id}. Accessible at {source_url}. {lic['code']}",
        source_url=source_url, audio_url=normalize_url(rec.get("file", ""), scheme), local_path=str(local_path),
        sha256=sha, bytes=nbytes, downloaded_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


# ----------------------------------------------------------------------------- download
def download_file(url, dest: Path, headers, sleep=time.sleep):
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = http_get(url, headers, sleep=sleep)
    if len(data) < 1024:
        raise FetchError(f"suspiciously small download ({len(data)} bytes) from {url}: likely an error/bot-check page")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)                                   # atomic: no half-written files
    return hashlib.sha256(data).hexdigest(), len(data)


# ----------------------------------------------------------------------------- main
def load_species(config_path: Path, group: str, only):
    cfg = json.loads(config_path.read_text())
    species = cfg["species"]
    for s in species:
        for field in ("scientific_name", "group", "xc_queries"):
            if field not in s:
                raise FetchError(f"{config_path}: species entry missing '{field}': {s}")
    if group != "all":
        species = [s for s in species if s["group"] == group]
    if only:
        wanted = {o.lower() for o in only}
        species = [s for s in species if s["scientific_name"].lower() in wanted]
        missing = wanted - {s["scientific_name"].lower() for s in species}
        if missing:
            raise FetchError(f"species not in config (check spelling): {sorted(missing)}")
    return species


def run(args, sleep=time.sleep) -> dict:
    load_dotenv(PROJECT_ROOT / ".env")
    key = args.key or os.environ.get("XENO_CANTO_API_KEY", "")
    if not key:
        raise AuthError("No API key. Set XENO_CANTO_API_KEY (or pass --key). Get one at https://xeno-canto.org/account")
    ua = args.user_agent or os.environ.get("XC_USER_AGENT") or "cws-bioacoustics-prototype/0.1 (academic research; set XC_USER_AGENT with your contact)"
    headers = {"User-Agent": ua, "Accept": "application/json"}
    scheme = urllib.parse.urlparse(args.base_url).scheme or "https"
    allowed = {a.strip().upper() for a in args.allow_licenses.split(",") if a.strip()}
    manifest_path, out_dir = Path(args.manifest), Path(args.out)
    existing = {} if args.dry_run else read_manifest(manifest_path)
    species = load_species(Path(args.config), args.group, args.species)
    if not species:
        raise FetchError("no species selected: check --group / --species")

    report = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dry_run": args.dry_run,
              "filters": dict(quality=args.quality, country=args.country, allowed_licenses=sorted(allowed),
                              min_length_s=args.min_length_s), "species": []}
    for sp in species:
        name = sp["scientific_name"]
        entry = dict(scientific_name=name, query_used=None, available=0, after_filters=0, downloaded=0,
                     already_had=0, failed=0, dropped={}, license_counts={}, warnings=[])
        recs, total, used = [], 0, None
        for fragment in sp["xc_queries"]:
            query = build_query(fragment, args.quality, args.country)
            recs, total = search(args.base_url, key, query, args.per_page, headers, args.delay,
                                 cap=args.max_per_species * 5, sleep=sleep)
            if recs:
                used = query
                break
            sleep(args.delay)
        entry["query_used"], entry["available"] = used, total
        if not recs:
            entry["warnings"].append("ZERO recordings for every query alias. Check taxonomy/spelling, or relax "
                                     "--quality / --country (rare Indian species often have few grade-A recordings).")
            report["species"].append(entry)
            print(f"[!!] {name}: 0 recordings")
            continue
        picked, dropped = select_recordings(recs, allowed, args.min_length_s, args.max_per_species)
        entry["after_filters"], entry["dropped"] = len(picked), dropped
        for r in picked:
            code = parse_license(r.get("lic", ""))["code"]
            entry["license_counts"][code] = entry["license_counts"].get(code, 0) + 1
        if len(picked) < args.max_per_species:
            entry["warnings"].append(f"only {len(picked)} usable recordings (wanted {args.max_per_species})")

        if not args.dry_run:
            for r in picked:
                xc_id = str(r["id"])
                ext = Path(r.get("file-name", "")).suffix.lower() or ".mp3"
                dest = out_dir / slug(name) / f"XC{xc_id}_{slug(name)}{ext}"
                if xc_id in existing and dest.exists():
                    entry["already_had"] += 1
                    continue
                try:
                    sha, nbytes = download_file(normalize_url(r.get("file", ""), scheme), dest, headers, sleep=sleep)
                except FetchError as e:
                    entry["failed"] += 1
                    entry["warnings"].append(f"XC{xc_id}: {redact(str(e), key)}")
                    continue
                row = manifest_row(r, sp, dest, sha, nbytes, scheme)
                append_manifest(manifest_path, row)
                existing[xc_id] = row
                entry["downloaded"] += 1
                sleep(args.delay)
        report["species"].append(entry)
        tag = "OK " if not entry["warnings"] else "!! "
        print(f"[{tag}] {name}: {total} on XC -> {entry['after_filters']} usable"
              + ("" if args.dry_run else f", {entry['downloaded']} downloaded, {entry['already_had']} already had, {entry['failed']} failed"))

    nc = sum(c for e in report["species"] for k, c in e["license_counts"].items() if "NC" in k)
    all_kept = sum(e["after_filters"] for e in report["species"])
    report["summary"] = dict(species=len(report["species"]), usable_recordings=all_kept, non_commercial_recordings=nc,
                             zero_hit_species=[e["scientific_name"] for e in report["species"] if e["available"] == 0])
    if not args.dry_run:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2))
    print(f"\n{all_kept} usable recordings across {len(report['species'])} species; {nc} carry a NON-COMMERCIAL licence "
          f"(fine for research, restricts commercial redistribution).")
    if report["summary"]["zero_hit_species"]:
        print("Zero-hit species:", ", ".join(report["summary"]["zero_hit_species"]))
    return report


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(PROJECT_ROOT / "config" / "species_config.json"))
    p.add_argument("--group", choices=["birds", "bats", "all"], default="birds")
    p.add_argument("--species", nargs="*", help="only these scientific names")
    p.add_argument("--out", default=str(PROJECT_ROOT / "data" / "raw"))
    p.add_argument("--manifest", default=str(PROJECT_ROOT / "data" / "dataset_manifest.csv"))
    p.add_argument("--report", default=str(PROJECT_ROOT / "data" / "fetch_report.json"))
    p.add_argument("--max-per-species", type=int, default=40)
    p.add_argument("--quality", default="A", help="Xeno-canto quality tag (A best); '' for any")
    p.add_argument("--country", default="India", help="country tag; '' for worldwide")
    p.add_argument("--allow-licenses", default=",".join(DEFAULT_ALLOWED),
                   help="comma list of BY,BY-SA,BY-NC,BY-NC-SA,BY-ND,BY-NC-ND,CC0 (ND excluded by default)")
    p.add_argument("--min-length-s", type=float, default=5.0)
    p.add_argument("--per-page", type=int, default=100)
    p.add_argument("--delay", type=float, default=1.0, help="seconds between requests (be polite)")
    p.add_argument("--key", help="API key (prefer the XENO_CANTO_API_KEY env var)")
    p.add_argument("--user-agent", help="descriptive User-Agent incl. contact email (v3 requires one)")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--dry-run", action="store_true", help="search only: report counts, download nothing")
    return p.parse_args(argv)


if __name__ == "__main__":
    try:
        run(parse_args())
    except AuthError as e:
        sys.exit(f"AUTH ERROR: {e}")
    except FetchError as e:
        sys.exit(f"ERROR: {e}")
    except KeyboardInterrupt:
        sys.exit("\nInterrupted. Re-run the same command to resume; finished downloads are kept.")
