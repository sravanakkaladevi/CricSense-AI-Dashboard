from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('mobile', views.mobile, name='mobile'),
    path('qr_code', views.qr_code, name='qr_code'),
    path('video_feed', views.video_feed, name='video_feed'),
    path('api/toggle_detection', views.toggle_detection, name='toggle_detection'),
    path('api/toggle_camera', views.toggle_camera, name='toggle_camera'),
]
