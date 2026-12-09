import json

from django.core.management.base import BaseCommand

from insight.core.agents import AgentOrchestrator


class Command(BaseCommand):
    help = "Ask the agent pipeline a question from the terminal."

    def add_arguments(self, parser):
        parser.add_argument("question")
        parser.add_argument("--json", action="store_true", help="print the full JSON result")

    def handle(self, *args, **opts):
        res = AgentOrchestrator().ask(opts["question"])
        if opts["json"]:
            self.stdout.write(json.dumps(res, indent=2, default=str))
            return
        self.stdout.write(f"\nQ: {res['question']}\nA: {res['answer']}\n")
        self.stdout.write(f"intent={res['intent']}  confidence={res['confidence']}  groundedness={res['groundedness']}  {res['latency_ms']} ms")
        for c in res["citations"]:
            self.stdout.write(f"  [{c['ref']}] {c['document']} (score {c['score']})")
        for t in res["trace"]:
            self.stdout.write(f"  - {t['agent']:<9} {t['ms']:>7} ms  {t['summary']}")
