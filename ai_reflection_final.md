# Final Reflection on Generative AI Usage

**Team:** Everest Intelligence  
**Course:** AI & Visualization — JKU Linz

**Phase I — AI-assisted pair:** Rudra Prasad Dhungana (K12534884) and Sandesh Ghimire (K12452503).

**Phase II — AI-assisted pair:** Aditya Khadka (K12542755) and Aaditya Jha (K12542756).

## Phase I

In Phase I, Pair A used AI to help with coding, debugging, exploring research questions and creating visualizations. AI suggested comparing clean and corrupted images, which helped us identify changes in confusion patterns and high-confidence errors. It also helped us explore different visualization designs, such as slope charts and interactive image explorers.

Meanwhile, Pair B worked without generative AI and investigated image corruptions using blur experiments and an interactive dashboard. An interesting finding was that mild Gaussian blur improved Traffic Signals accuracy from 62.78% to 77.22%, even though overall accuracy decreased. Both pairs found that certain types of blur could help this class. This showed us that working without AI can also lead to useful and unexpected discoveries.

## Phase II

After switching roles, Pair A focused on internal representations and found that incorrectly classified images could become more similar to the predicted class in deeper layers. Pair B used AI to investigate attention and feature attribution. P2 also reported AI assistance during the designated human-only phase, so the comparison was not strictly between AI-assisted and AI-free work.

AI helped Pair B implement attention rollout, create visualizations and explore follow-up questions. Instead of relying only on attention maps, we measured attention in different regions of the traffic sign and compared changes across groups of images. Human judgment was necessary when checking the annotations, and nine unreliable masks were excluded.

In the Integrated Gradients investigation, we compared highly attributed patches with random patches. We also corrected the sampling approach and separated pilot results from the main experiment. These checks helped us make more reliable conclusions rather than simply trusting the generated code or visualizations.

## Challenges and lessons learned

AI was useful, but its suggestions were not always correct. Some examples from our experience were:

- AI reported 360 Traffic Signals images instead of the actual 180.
- AI suggested that some incorrectly classified images were darker, but our brightness measurements showed the opposite pattern on average.
- Some generated charts had overlapping labels, truncated legends or unsuitable scales. We adjusted them after inspecting the real outputs.
- Some coding suggestions did not work in our environment and required further debugging.

As the project progressed, we became more careful about how we used AI. Instead of asking broad questions, we provided actual code, results and error messages and asked more specific questions. We tested suggestions before applying them to the full experiment.

## Conclusion

AI helped us save time, explore different visualization techniques and implement more complex analyses. However, the investigations also showed that human reasoning is important for selecting research questions, checking data and interpreting results. Both pairs made meaningful discoveries using different approaches, and we cannot conclude that one approach was better simply because it used AI.

Our main takeaway is that AI is a useful tool for supporting research, but its suggestions should always be checked against actual results. We learned to verify generated code, question unsupported interpretations and avoid making stronger claims than our evidence allows.
