"""How many games Backblaze holds, by folder, rank and year, and how many of them have labels. It reads and changes nothing.

Every shard has a small file (0.2 MB) that names its games with their rank and date. This reads all of those, over 16
connections, and keeps none on the disk. What the window shows ends up in the public repository, so it shows sums only:
no player's name, no key, and folders that don't look like game data only as one line.
"""
import argparse
import http.client
import json
import re
import sys
import time
import urllib.parse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from get_shards import API, BUCKET, LABELS, Refused, sign_in

STATES = re.compile(r"(.+)/shard_(\d+)\.json")
KNOWN = re.compile(r"hz|idm|replay|shard|model|dataset|rank|champ|legend|gc|ssl|c[123]\b|1v1|duel", re.I)
RANKS = "supersonic-legend", "grand-champion-3", "grand-champion-2", "grand-champion-1", "grand-champion", "champion-3", "champion-2", "champion-1"
ON_THE_PC = 110  # its shards are 0 to 109


def read(store, name):
    """What a small JSON file in the bucket says. None if Backblaze doesn't hand it out, so that the others are counted all the same."""
    for wait in (1, 2, 4, 8, 16, None):
        token, why = store.token, ""
        try:
            link = store.connect(store.files)
            try:
                link.request("GET", f"/file/{BUCKET}/{urllib.parse.quote(name)}", headers={"Authorization": token})
                answer = link.getresponse()
                text, why = answer.read(), answer.status
            finally:
                link.close()
            if why == 200:
                return json.loads(text)
            if why == 401:
                store.sign_in(token)
        except (OSError, http.client.HTTPException, ValueError) as e:
            why = type(e).__name__
        if wait is None or why == 403:  # 403: the day's limit is reached, or the key may not read
            print(f"Backblaze doesn't hand out {name} ({why}).", flush=True)
            return None
        time.sleep(wait)


def games(about):
    """(id, rank, month, hours) of each game in a shard. None if the file is missing or laid out in another way."""
    if not isinstance(about, dict) or not {"fps", "replays"} <= about.keys() or not all(isinstance(g, dict) and "length" in g for g in about["replays"]):
        return None
    return [(int(g["id"].replace("-", ""), 16) if re.fullmatch(r"[0-9a-f-]{36}", str(g.get("id"))) else g.get("id"), str(g.get("rank")),
             str(g.get("date"))[:7], g["length"] / about["fps"] / 3600) for g in about["replays"]]


def table(rows):
    """Games by rank, with those that have labels. rows: (game, has labels)"""
    every, labelled = Counter(g[1] for g, _ in rows), Counter(g[1] for g, has in rows if has)
    for rank in sorted(every, key=lambda rank: (RANKS.index(rank) if rank in RANKS else len(RANKS), rank)):
        print(f"    {rank:20}{every[rank]:>10,} games, {every[rank] / len(rows):>4.0%}   with labels {labelled[rank]:>10,}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default=API, help="For testing only")
    args = p.parse_args()

    store = sign_in(args.api)
    if store is None:
        sys.exit("STOPPED: without keys nothing can be counted. Double-click again when you have them.")
    print(f"Signed in. Nothing more to type. This takes a few minutes. This key may {'read and write' if 'writeFiles' in store.may else 'only read'}.", flush=True)
    try:
        files = {name: size for name, (size, _) in store.list().items()}
        folders = defaultdict(list)
        for name, size in files.items():
            folder = "/".join(name.split("/")[:-1][:2])
            folders[folder if KNOWN.search(folder) else "everything else"].append(size)
        print("\n=== What is in the bucket", flush=True)
        for folder, sizes in sorted(folders.items(), key=lambda f: -sum(f[1])):
            print(f"  {folder:50}{len(sizes):>10,} files{sum(sizes) / 1e9:>10,.1f} GB", flush=True)

        shards = defaultdict(dict)
        for name in files:
            if match := STATES.fullmatch(name):
                shards[match[1]][int(match[2])] = name
        with ThreadPoolExecutor(16) as pool:
            found = {folder: dict(zip(some, pool.map(lambda name: games(read(store, name)), some.values()))) for folder, some in shards.items()}
    except Refused as e:
        sys.exit(f"STOPPED: {e}.")

    seen = Counter()
    for folder, some in sorted(found.items()):
        if odd := [i for i in some if some[i] is None]:
            print(f"\n{folder}: {len(odd):,} shards aren't counted, their file is missing or laid out in another way.", flush=True)
            some = {i: those for i, those in some.items() if those is not None}
        base, _, rank = folder.partition("/")
        has = {i for i in some if f"{base}-idm-v2/{rank}/shard_{i:05d}{LABELS[0]}" in files}
        rows = [(game, i in has) for i, those in some.items() for game in those]
        seen.update({game[0] for game, _ in rows})
        months = sorted(game[2] for game, _ in rows)
        print(f"\n=== {folder}: {len(some):,} shards, {len(has):,} of them with labels\n  {len(rows):,} games, {sum(game[3] for game, _ in rows):,.0f} hours, "
              f"{months[0]} to {months[-1]}. Each once: {len({game[0] for game, _ in rows}):,}" if rows else f"\n=== {folder}: no games", flush=True)
        table(rows)
        years = Counter(month[:4] for month in months)
        print("    by year: " + ", ".join(f"{year} {n:,}" for year, n in sorted(years.items())), flush=True)
        if folder == "v2-15hz/gc":
            print(f"  Its shards 0 to {ON_THE_PC - 1}, those on the PC:", flush=True)
            table([(game, i in has) for i, those in some.items() if i < ON_THE_PC for game in those])
    print(f"\nDifferent games in all folders together: {len(seen):,}. In more than one folder: {sum(n > 1 for n in seen.values()):,}.", flush=True)


if __name__ == "__main__":
    main()
