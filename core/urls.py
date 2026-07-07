from django.urls import path
from django.contrib.auth import views as auth_views
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('login/', auth_views.LoginView.as_view(template_name='login.html'), name='login'),
    path('logout/', auth_views.LogoutView.as_view(), name='logout'),
    path('register/', views.register, name='register'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('models/', views.model_comparison, name='model_comparison'),
    path('predict/', views.predict, name='predict'),
    path('events/', views.event_analysis, name='event_analysis'),
    path('history/', views.prediction_history, name='prediction_history'),
    
    # Dataset Management
    path('dataset/upload/', views.dataset_upload, name='dataset_upload'),
    path('dataset/load-default/', views.load_default_dataset, name='load_default_dataset'),
    path('dataset/clear/', views.clear_database, name='clear_database'),
    
    # Advanced features
    path('events/compare/', views.event_comparison, name='event_comparison'),
    path('influence/', views.influence_analysis, name='influence_analysis'),
    path('recommendations/', views.ai_recommendations, name='ai_recommendations'),
    path('reports/pdf/', views.reports_pdf, name='reports_pdf'),
    path('models/retrain/', views.retrain_models, name='retrain_models'),
    
    # API endpoints
    path('api/predict/', views.api_predict, name='api_predict'),
    path('api/event-data/', views.api_event_data, name='api_event_data'),
]

