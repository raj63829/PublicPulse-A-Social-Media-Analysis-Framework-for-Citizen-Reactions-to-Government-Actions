from django.db import models
from django.contrib.auth.models import User
from django.db.models.signals import post_save
from django.dispatch import receiver


class Dataset(models.Model):
    name = models.CharField(max_length=255)
    file = models.FileField(upload_to='datasets/', null=True, blank=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    uploaded_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True)
    row_count = models.IntegerField(default=0)

    def __str__(self):
        return f"{self.name} ({self.row_count} rows)"


class Profile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='profile')
    bio = models.TextField(blank=True)
    avatar = models.ImageField(upload_to='avatars/', null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username}'s Profile"


@receiver(post_save, sender=User)
def create_user_profile(sender, instance, created, **kwargs):
    if created:
        Profile.objects.create(user=instance)


@receiver(post_save, sender=User)
def save_user_profile(sender, instance, **kwargs):
    if hasattr(instance, 'profile'):
        instance.profile.save()
    else:
        Profile.objects.create(user=instance)


class SocialMediaPost(models.Model):
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name='posts', null=True, blank=True)
    post_id = models.IntegerField(unique=True)
    event_name = models.CharField(max_length=255)
    post_text = models.TextField()
    likes_count = models.IntegerField(default=0)
    retweets_count = models.IntegerField(default=0)
    reply_count = models.IntegerField(default=0)
    quote_count = models.IntegerField(default=0)
    followers_count = models.IntegerField(default=0)
    friends_count = models.IntegerField(default=0)
    listed_count = models.IntegerField(default=0)
    statuses_count = models.IntegerField(default=0)
    sentiment_label = models.CharField(max_length=20)
    sentiment_score = models.FloatField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Post {self.post_id} - {self.event_name}"

    class Meta:
        ordering = ['-post_id']


class PredictionHistory(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    input_text = models.TextField()
    predicted_sentiment = models.CharField(max_length=20)
    model_used = models.CharField(max_length=50, default='Naive Bayes')
    confidence = models.FloatField(default=0.0)
    
    # Input stats for Influence Score Calculation
    likes_count = models.IntegerField(null=True, blank=True)
    retweets_count = models.IntegerField(null=True, blank=True)
    reply_count = models.IntegerField(null=True, blank=True)
    quote_count = models.IntegerField(null=True, blank=True)
    followers_count = models.IntegerField(null=True, blank=True)
    
    # Computed scores
    influence_score = models.FloatField(null=True, blank=True)
    public_sentiment_score = models.FloatField(null=True, blank=True)
    public_sentiment_label = models.CharField(max_length=30, null=True, blank=True)
    
    prediction_date = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.user.username} - {self.predicted_sentiment} ({self.prediction_date.strftime('%d %b %Y')})"

    class Meta:
        ordering = ['-prediction_date']

