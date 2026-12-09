from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("api/health/", views.health),
    path("api/ingest/", views.ingest),
    path("api/documents/", views.documents),
    path("api/ask/", views.ask),
    path("api/analytics/", views.analytics),
]
