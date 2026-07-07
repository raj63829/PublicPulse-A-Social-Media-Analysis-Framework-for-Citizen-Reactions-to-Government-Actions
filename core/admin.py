from django.contrib import admin
from .models import SocialMediaPost, PredictionHistory, Dataset, Profile


@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ['name', 'row_count', 'uploaded_by', 'uploaded_at']
    list_filter = ['uploaded_at']
    search_fields = ['name']


@admin.register(Profile)
class ProfileAdmin(admin.ModelAdmin):
    list_display = ['user', 'created_at']
    search_fields = ['user__username']


@admin.register(SocialMediaPost)
class SocialMediaPostAdmin(admin.ModelAdmin):
    list_display = ['post_id', 'event_name', 'sentiment_label', 'likes_count', 'created_at']
    list_filter = ['event_name', 'sentiment_label']
    search_fields = ['post_text', 'event_name']


@admin.register(PredictionHistory)
class PredictionHistoryAdmin(admin.ModelAdmin):
    list_display = ['user', 'predicted_sentiment', 'model_used', 'confidence', 'prediction_date']
    list_filter = ['predicted_sentiment', 'model_used']

