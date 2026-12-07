# Two-minute video script: Shelter Copilot (Project 2)

About 290 words. Screen directions in brackets.

**[0:00 to 0:15] Hook.** [Problem slide]
In Project 1 we learned that better listings, not vet records, get shelter animals adopted faster. But in our data, a third of listings have under 30 words, and shelter volunteers everywhere don’t have time to rewrite them.

**[0:15 to 0:40] The agent.** [Workflow slide, then the app running live]
Shelter Copilot does that weekly work for any shelter. We built and tested it on PetFinder.my data from Malaysia. It ranks animals by how long they’ll wait, rewrites thin bios in English and the local language, reviews each main photo, prices actions and builds a spending plan. Then it stops. The manager approves every bio and every ringgit.

**[0:40 to 1:00] Why it’s safe.** [Design slide]
Every number comes from a tool, not the AI’s guess. Every bio passes a fact check against the shelter’s records. Vet care is always costed, never traded away. And public descriptions are treated as data, so hidden instructions get flagged, not followed.

**[1:00 to 1:30] Does it work?** [Results chart, then stress table]
On five real shelters, its plans saved 1.7 times the animal-days of spending on vet care first. A chatbot without tools blew the budget in both shelters we tested. In stress tests, it refused a prompt injection, handled a zero budget, and said “infeasible” when the board’s rule couldn’t work.

**[1:30 to 1:50] What testing taught us.** [Lessons chart]
Our first version called unvaccinated puppies “healthy” and advertised animals already adopted. Evaluation caught both. After the fixes, misleading bios fell from 24% to 2%, using a model a twentieth of the price.

**[1:50 to 2:00] Ask.** [Limits slide]
Next step: a four-week pilot with one partner shelter, recalibrated on its own adoptions, with human approval on every bio.
