from django.core.management.base import BaseCommand

from insight.core.ingestion import ingest_directory


class Command(BaseCommand):
    help = "Ingest every .txt/.md file in a directory (idempotent)."

    def add_arguments(self, parser):
        parser.add_argument("path", nargs="?", default="data/sample_docs")

    def handle(self, *args, **opts):
        stats = ingest_directory(opts["path"])
        self.stdout.write(self.style.SUCCESS(f"Ingested {stats['created']} new, skipped {stats['skipped']} duplicate(s)."))
