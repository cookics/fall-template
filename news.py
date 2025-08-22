import os
import requests
import dotenv
import asyncio
import forecasting_tools
from asknews_sdk import AskNewsSDK

# Load environment variables from .env file
dotenv.load_dotenv()

# Get API credentials from environment variables
ASKNEWS_CLIENT_ID = os.getenv("ASKNEWS_CLIENT_ID")
ASKNEWS_SECRET = os.getenv("ASKNEWS_SECRET")
EXA_API_KEY = os.getenv("EXA_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY")


# API Base URL
ASKNEWS_API_URL = "https://api.asknews.app/v1/news/search"

GET_NEWS = True

def fetch_enriched_news(
    query: str,
    num_articles: int = 5,
    historical: bool = False,
    strategy: str = "latest news",
    sentiment: str = None,
    categories: list[str] = None,
    countries: list[str] = None,
    languages: list[str] = None,
):
    """
    Fetches enriched real-time news from the AskNews API.

    Parameters:
        query (str): Search query string (keywords, phrases, or natural language)
        num_articles (int): Number of articles to return (default: 5)
        historical (bool): Search historical news archive (default: False, last 48h)
        strategy (str): Search strategy ('latest news', 'news knowledge', 'default')
        sentiment (str): Filter articles by sentiment (e.g., 'positive', 'negative')
        categories (list[str]): Filter by news categories (e.g., ['Science', 'Politics'])
        countries (list[str]): Filter by country codes (e.g., ['US', 'GB'])
        languages (list[str]): Filter by language codes (e.g., ['en', 'fr'])

    Returns:
        list: A list of articles with key details.
    """

    if not ASKNEWS_CLIENT_ID or not ASKNEWS_SECRET:
        raise ValueError("AskNews API credentials not found in .env file.")

    headers = {
        "Authorization": f"Bearer {ASKNEWS_SECRET}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    # Construct request parameters
    payload = {
        "query": query,
        "n_articles": num_articles,
        "return_type": "dicts",  # Get structured metadata-rich response
        "historical": historical,
        "strategy": strategy,  # "latest news" (past 24h) or "news knowledge" (past 60 days)
    }

    if sentiment:
        payload["sentiment"] = sentiment
    if categories:
        payload["categories"] = categories
    if countries:
        payload["countries"] = countries
    if languages:
        payload["languages"] = languages

    response = requests.get(ASKNEWS_API_URL, headers=headers, params=payload)

    if response.status_code != 200:
        raise RuntimeError(f"Error fetching articles: {response.status_code}, {response.text}")

    articles = response.json()

    # Extract relevant fields from API response
    formatted_articles = []
    for article in articles:
        formatted_articles.append({
            "Title": article["title"],
            "Summary": article["summary"],
            "Source": article["source_id"],
            "Country": article["country"],
            "Language": article["language"],
            "Publication Date": article["pub_date"],
            "Article URL": article["article_url"],
            "Sentiment": article.get("sentiment", "N/A"),
            "Keywords": article.get("keywords", []),
            "Classification": article.get("classification", "N/A"),
        })

    return formatted_articles

# Example Usage
if __name__ == "__main__":
    search_query = "Artificial Intelligence"
    articles = fetch_enriched_news(
        query=search_query, num_articles=5, categories=["Technology", "Science"]
    )

    print("\n🔹 Enriched News Articles:")
    for idx, article in enumerate(articles, start=1):
        print(f"\n🔹 Article {idx}:")
        for key, value in article.items():
            print(f"   {key}: {value}")


def run_research(question: str) -> str:
    research = ""
    if GET_NEWS == True:
        research = call_exa_smart_searcher(question)
        """
        if ASKNEWS_CLIENT_ID and ASKNEWS_SECRET:
            research = call_asknews(question)
        elif EXA_API_KEY:
            research = call_exa_smart_searcher(question)
        elif PERPLEXITY_API_KEY:
            research = call_perplexity(question)
        else:
            raise ValueError("No API key provided")
        """
    else:
        research = "No research done"

    print(f"########################\nResearch Found:\n{research}\n########################")

    return research

def call_perplexity(question: str) -> str:
    url = "https://api.perplexity.ai/chat/completions"
    api_key = PERPLEXITY_API_KEY
    headers = {
        "accept": "application/json",
        "authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }
    payload = {
        "model": "llama-3.1-sonar-huge-128k-online",
        "messages": [
            {
                "role": "system",
                "content": """
                You are an assistant to a superforecaster.
                The superforecaster will give you a question they intend to forecast on.
                To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
                You do not produce forecasts yourself.
                """,
            },
            {
                "role": "user",
                "content": question,
            },
        ],
    }
    response = requests.post(url=url, json=payload, headers=headers)
    if not response.ok:
        raise Exception(response.text)
    content = response.json()["choices"][0]["message"]["content"]
    return content

def call_exa_smart_searcher(question: str) -> str:
    if OPENAI_API_KEY is None:
        searcher = forecasting_tools.ExaSearcher(
            include_highlights=True,
            num_results=10,
        )
        highlights = asyncio.run(searcher.invoke_for_highlights_in_relevance_order(question))
        prioritized_highlights = highlights[:10]
        combined_highlights = ""
        for i, highlight in enumerate(prioritized_highlights):
            combined_highlights += f'[Highlight {i+1}]:\nTitle: {highlight.source.title}\nURL: {highlight.source.url}\nText: "{highlight.highlight_text}"\n\n'
        response = combined_highlights
    else:
        searcher = forecasting_tools.SmartSearcher(
            temperature=0,
            num_searches_to_run=2,
            num_sites_per_search=10,
        )
        prompt = (
            "You are an assistant to a superforecaster. The superforecaster will give"
            "you a question they intend to forecast on. To be a great assistant, you generate"
            "a concise but detailed rundown of the most relevant news, including if the question"
            "would resolve Yes or No based on current information. You do not produce forecasts yourself."
            f"\n\nThe question is: {question}"
        )
        response = asyncio.run(searcher.invoke(prompt))

    return response

def call_asknews(question: str) -> str:
    """
    Use the AskNews `news` endpoint to get news context for your query.
    The full API reference can be found here: https://docs.asknews.app/en/reference#get-/v1/news/search
    """
    ask = AskNewsSDK(
        client_id=ASKNEWS_CLIENT_ID, client_secret=ASKNEWS_SECRET, scopes=set(["news"])
    )

    hot_response = ask.news.search_news(
        query=question,
        n_articles=6,
        return_type="both",
        strategy="latest news",
    )

    historical_response = ask.news.search_news(
        query=question,
        n_articles=10,
        return_type="both",
        strategy="news knowledge",
    )

    hot_articles = hot_response.as_dicts
    historical_articles = historical_response.as_dicts
    formatted_articles = "Here are the relevant news articles:\n\n"

    if hot_articles:
        hot_articles = [article.__dict__ for article in hot_articles]
        hot_articles = sorted(hot_articles, key=lambda x: x["pub_date"], reverse=True)

        for article in hot_articles:
            pub_date = article["pub_date"].strftime("%B %d, %Y %I:%M %p")
            formatted_articles += f"**{article['eng_title']}**\n{article['summary']}\nOriginal language: {article['language']}\nPublish date: {pub_date}\nSource:[{article['source_id']}]({article['article_url']})\n\n"

    if historical_articles:
        historical_articles = [article.__dict__ for article in historical_articles]
        historical_articles = sorted(
            historical_articles, key=lambda x: x["pub_date"], reverse=True
        )

        for article in historical_articles:
            pub_date = article["pub_date"].strftime("%B %d, %Y %I:%M %p")
            formatted_articles += f"**{article['eng_title']}**\n{article['summary']}\nOriginal language: {article['language']}\nPublish date: {pub_date}\nSource:[{article['source_id']}]({article['article_url']})\n\n"

    if not hot_articles and not historical_articles:
        formatted_articles += "No articles were found.\n\n"
        return formatted_articles

    return formatted_articles
