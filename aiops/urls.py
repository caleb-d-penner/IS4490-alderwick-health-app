from django.urls import path

from . import views

app_name = "aiops"

urlpatterns = [
    path("", views.index, name="index"),
    path("assistant-quality/", views.assistant_quality, name="assistant_quality"),
    path("assistant-quality/<int:pk>/", views.assistant_case, name="assistant_case"),
]
