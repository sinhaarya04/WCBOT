# Presentation Script — World Cup 2026 GenAI Chatbot
## 6-Minute Video Walkthrough — Arzu Malkoch

---

### SLIDE 1: Title (0:00 - 0:25)

"Hi everyone, my name is Arzu Malkoch. I'm an Industrial Engineering major with a minor in Business Administration. So for this hackathon, I built a World Cup 2026 GenAI Chatbot — basically an AI system that can answer questions about World Cup history, predict match outcomes, and simulate the entire 104-match tournament. And honestly, part of the motivation was personal — I'm from Türkiye, and Türkiye is in the World Cup this year, so I was already pretty excited about the tournament and wanted to build something around it."

---

### SLIDE 2: Problem & Motivation (0:25 - 1:00)

"So the 2026 World Cup is going to be the biggest ever — 48 teams for the first time, 12 groups, 104 matches, hosted across the US, Canada, and Mexico. That's a lot of football to try to predict.

I wanted to build something that goes beyond just picking winners. The system I built can answer any question about World Cup history going back to 1930, give you structured predictions with actual reasoning — not just 'this team wins' but why and with what confidence — and it can simulate the entire tournament from group stage through the Final.

On the tech side, I'm using GPT-4o-mini to keep API costs low, FAISS for local vector search, and LangChain with LangGraph for the agent framework. Everything runs in a single Jupyter notebook."

---

### SLIDE 3: Architecture (1:00 - 1:30)

"Here's how the whole system works. On the left we start with historical data — every World Cup match since 1930, Euro matches from 2016 to 2024, and Nations League results. That's about 1,664 documents. These get embedded using OpenAI's text-embedding-3-small and stored in a FAISS vector index locally.

When you ask the chatbot a question, the LangGraph ReAct agent figures out which tool to use. There are four: historical search using RAG, head-to-head comparison, match prediction, and full bracket generation. It also has conversation memory so you can ask follow-up questions naturally."

---

### SLIDE 4: Data Pipeline (1:30 - 1:55)

"Quick walkthrough of the data. Seven different sources, 1,664 documents total. The biggest chunk is 964 World Cup matches going all the way back to 1930 — scores, venues, goalscorers, even expected goals data. Then we have Nations League, Euro matches, and the actual 2026 fixtures and team profiles with FIFA seeds and group assignments. Each record becomes a natural-language document with metadata and gets embedded into FAISS for similarity search."

---

### SLIDE 5: RAG Q&A Demo (1:55 - 2:30)

"First feature — RAG-powered Q&A. You can ask the chatbot anything about World Cup history and it retrieves relevant documents from the index and generates an answer based on actual evidence.

We tested a bunch of questions. 'How many times has Brazil won the World Cup?' — correctly returns five titles with all the years. 'Tell me about the 2014 Brazil-Germany semi-final' — gives the full 7-1 scoreline with every goalscorer. What's cool is if you then ask 'Who scored in that match?' as a follow-up, the agent remembers you're talking about Brazil-Germany because of the conversation memory. We also tested cross-dataset stuff, like asking about Spain in Euro 2024, and it correctly pulls from our Euro data."

---

### SLIDE 6: Match Predictions (2:30 - 3:00)

"Second feature — structured match predictions. This isn't just 'Team A wins.' The agent gives you a predicted score, confidence level, the key factors behind the prediction, and the limitations.

For Argentina vs Brazil, the agent predicts Argentina 2-1 with high confidence and explains why — FIFA ranking, being the 2022 champions, strong recent form. But it also tells you what it can't account for — injuries, tactical changes, rivalry pressure. That transparency matters. You should know what the prediction is based on and where it could be wrong."

---

### SLIDE 7: Bracket Generation (3:00 - 3:35)

"This is probably the most complex part. I built a bracket generator that simulates all 104 matches. It predicts every group match, computes standings using FIFA tiebreaker rules, ranks the third-place teams, solves the Round of 32 slot assignment with a backtracking algorithm, and runs every knockout match through the Final.

On the left — predicted group standings for all 12 groups. Green means qualified, orange is third place, red is eliminated. And yes, I was happy to see Türkiye topping Group D in the heuristic model. On the right is the champion's path through the knockout stage."

---

### SLIDE 8: Multi-Scenario Comparison (3:35 - 4:15)

"One of the innovation features — multi-scenario comparison. I run the same bracket with two different strategies.

The heuristic uses only FIFA seed rankings. Instant, no API calls, pure math. The AI strategy calls GPT-4o-mini for every match and actually reasons about each one.

They agree on 68% of group matches — 49 out of 72. But there are 23 disagreements, and they're interesting. The heuristic predicts a lot of draws between similarly-seeded teams, while the AI picks clear winners. In the knockouts they diverge even more — different R32 winners, different semi-finalists, and completely different champions. Heuristic says Spain, AI says France. This comparison really shows where simple rules fall short and where AI reasoning adds value."

---

### SLIDE 9: Interactive Visualizations (4:15 - 4:45)

"I built three interactive widgets using ipywidgets, all inside the notebook — no code needed to use them.

The Group Explorer lets you pick any group A through L and toggle between heuristic and AI. Shows standings and all match results. The Head-to-Head Predictor lets you pick any two of the 48 teams, click Predict, and see both strategies side by side. And the Bracket Round Viewer lets you browse any round from Group Stage to the Final. You can see the screenshots here — everything is dropdown-driven and updates live."

---

### SLIDE 10: Explainability (4:45 - 5:15)

"Last innovation feature — explainability. I didn't want predictions to be a black box.

This chart breaks down what drives the predictions for the top 16 teams. Three factors: FIFA seed ranking at 50% weight, historical World Cup titles at 30%, and pot assignment at 20%. Brazil and Argentina score highest because they combine strong seeds with multiple titles.

This is the actual formula the heuristic uses. By visualizing it, you can see exactly what's influencing each prediction and decide for yourself whether those factors make sense for a given match."

---

### SLIDE 11: Evaluation (5:15 - 5:40)

"I want to be upfront about limitations. I tested the heuristic against five famous 2022 World Cup matches — deliberately chose upsets. It got 1 out of 5. Missed Saudi Arabia over Argentina, Japan over Germany, all of them. That's expected — seed-based models always pick the favorite.

Our known limitations: data only through 2022, no injury modeling, no tactics, possible bias toward teams with more historical data. Football is unpredictable — that's what makes it exciting. Paul the Octopus went 8 for 8. We just aim to be more transparent about our uncertainty."

---

### SLIDE 12: Summary (5:40 - 6:00)

"So to wrap up — six main features. RAG-powered Q&A over 1,664 documents, structured predictions with transparency, a full 104-match bracket simulator, multi-strategy comparison, interactive Jupyter widgets, and explainability overlays. All in one notebook.

This was a really fun project to build, especially with Türkiye in the tournament this year. Thanks for watching!"

---

## Recording Tips

- Talk like you're explaining to a friend, not reading — keep it conversational
- When a chart or screenshot is on screen, give viewers a second to look at it before explaining
- The Türkiye mentions are natural — don't force them, just let them land
- If short on time: condense slides 3 (architecture) and 4 (data pipeline)
- If long on time: you can switch to the live notebook for slides 5 and 9 and demo the widgets
- Target: 6 minutes total, roughly 30 seconds per slide
