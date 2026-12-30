import os
from datetime import date

from crewai import Agent, Crew, Process, Task, LLM
from crewai_tools import SerperDevTool
from dotenv import load_dotenv

llm = LLM("gpt-4o-mini")
# Load variables from .env (existing shell env vars take precedence)

load_dotenv()


# today Date and time
    
today = date.today().strftime("%B %d, %Y")

# Only the Researcher gets the web search tool
search = SerperDevTool()
    
# Research Agent
    
researcher = Agent(
    role="Senior Tech News Researcher",
    goal=(
        f"Find the top 3 significant, verifiable technology news stories "
        f"published on or right around {today} using web search."
    ),
    backstory=(
        "You are a fast, skeptical tech beat reporter who specializes in "
        "scanning breaking news and extracting verified facts from credible "
        "tech publications. You rely strictly on your search results instead "
        "of guessing."
    ),
    tools=[search],
    allow_delegation=False,
    verbose=True,
    llm=llm
)

# Writer Agent
    
writer = Agent(
    role="Tech Newsletter Writer",
    goal=(
        "Turn the Researcher's 3 tech stories into a crisp, engaging "
        "newsletter that is strictly 5 lines long."
    ),
    backstory=(
        "You are a veteran newsletter editor known for ultra-tight summaries "
        "that busy readers can scan in seconds. You have no web access and "
        "rely entirely on the Researcher's notes, without inventing stories "
        "or adding filler."
    ),
    tools=[],
    allow_delegation=False,
    verbose=True,
    llm =llm,
)

# Task for finding the News from the google search
    
find = Task(
    description=(
        f"Search the web for today's ({today}) top 3 technology news stories "
        "across AI, software, hardware, cybersecurity, or major tech companies. "
        "Pick 3 distinct, recent stories from reputable publications and avoid "
        "duplicate coverage of the same event."
    ),
    expected_output=(
        "A clean numbered list of exactly 3 tech news stories. "
        "For each story, provide:\n"
        "- Headline\n"
        "- One-sentence factual summary (include key names or numbers when reported)\n"
        "- Source name and publication date (or 'date not listed')\n"
        "- URL\n"
        "Include nothing else so the Writer can draft cleanly from these notes."
    ),
    agent=researcher,
)

# Task for Writing
    
write = Task(
    description=(
        "Using ONLY the 3 tech news stories passed in from the Researcher's "
        "task, draft a concise tech newsletter. Do not add new stories, do "
        "not go beyond the provided facts, and follow the exact 5-line format "
        "in expected_output."
    ),
    expected_output=(
        "EXACTLY 5 non-empty lines total—no blank lines, no intro, no outro, "
        "no markdown code fences, and no extra commentary:\n"
        "Tech in 5 lines\n"
        "1. <first story summarized in one concise line>\n"
        "2. <second story summarized in one concise line>\n"
        "3. <third story summarized in one concise line>\n"
        "Why it matters: <one concise line tying the stories together>"
    ),
    agent=writer,
    context=[find],
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[find, write],
    process=Process.sequential,
    verbose=True,
)

result = crew.kickoff()
print(result)


