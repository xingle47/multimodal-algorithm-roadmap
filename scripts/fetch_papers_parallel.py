"""Download arXiv PDFs concurrently while keeping the output readable.

The sequential downloader is too slow on the available connection. This
script reuses fetch_assets.download_paper and only parallelizes the network
requests; it downloads one paper.pdf and only fills a missing paper/README.md placeholder.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys

from course_catalog import COURSES
from fetch_assets import download_paper, ensure_paper_readme, generate_assets_doc


def one(course: dict) -> tuple[str, bool]:
    slug = course["slug"]
    ok = download_paper(slug, course)
    if ok:
        ensure_paper_readme(slug, course)
    return slug, ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="concurrent arXiv requests")
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 8:
        raise SystemExit("--workers must be between 1 and 8")

    results: list[tuple[str, bool]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, course) for course in COURSES]
        for future in as_completed(futures):
            slug, ok = future.result()
            results.append((slug, ok))
            print(f"{'OK' if ok else 'FAIL'} {slug}", flush=True)

    generate_assets_doc()
    failed = [slug for slug, ok in results if not ok]
    print(f"papers: {len(results) - len(failed)}/{len(results)} succeeded")
    if failed:
        print("failed:", ", ".join(sorted(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
