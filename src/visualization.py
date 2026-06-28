import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import pandas as pd
import os
from . import config

def plot_category_distribution(df):
    """Plot distribution of disease categories."""
    plt.figure(figsize=(12, 6))
    sns.countplot(
        data=df, 
        y=config.TARGET_COL, 
        order=df[config.TARGET_COL].value_counts().index,
        palette='viridis'
    )
    plt.title('Distribution of Disease Categories')
    plt.xlabel('Count')
    plt.ylabel('Disease Category')
    plt.tight_layout()
    plt.savefig(os.path.join(config.FIGURES_DIR, 'category_distribution.png'))
    return plt.gcf()

def plot_wordcloud(text_series, title):
    """Generate and plot a wordcloud for a text series."""
    text = " ".join(text_series.astype(str))
    wordcloud = WordCloud(
        width=800, height=400, 
        background_color='white',
        colormap='coolwarm'
    ).generate(text)
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title)
    plt.savefig(os.path.join(config.FIGURES_DIR, f'wordcloud_{title.lower().replace(" ", "_")}.png'))
    return plt.gcf()

def plot_summary_length_dist(df):
    """Plot distribution of summary lengths."""
    lengths = df[config.FEATURE_COL].astype(str).apply(len)
    fig = px.histogram(
        lengths, 
        nbins=50, 
        title='Distribution of Summary Text Lengths',
        labels={'value': 'Character Length', 'count': 'Frequency'},
        color_discrete_sequence=['#636EFA']
    )
    return fig
