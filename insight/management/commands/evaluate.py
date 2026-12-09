import json
from pathlib import Path

from django.core.management.base import BaseCommand

from insight.core.vectorstore import search


class Command(BaseCommand):
    help = "Retrieval evaluation on a golden set: Hit@k and MRR."

    def add_arguments(self, parser):
        parser.add_argument("--golden", default="data/eval/golden.json")
        parser.add_argument("--k", type=int, default=3)

    def handle(self, *args, **opts):
        golden = json.loads(Path(opts["golden"]).read_text())
        k, hits_at_k, rr_sum = opts["k"], 0, 0.0
        for item in golden:
            titles = [h.document for h in search(item["question"], k=k)]
            rank = titles.index(item["expected_document"]) + 1 if item["expected_document"] in titles else None
            hits_at_k += rank is not None
            rr_sum += 1 / rank if rank else 0.0
            mark = "PASS" if rank else "FAIL"
            self.stdout.write(f"{mark}  rank={rank}  {item['question']}")
        n = len(golden)
        self.stdout.write(self.style.SUCCESS(f"\nHit@{k}: {hits_at_k}/{n} = {hits_at_k / n:.2f}   MRR: {rr_sum / n:.3f}"))
