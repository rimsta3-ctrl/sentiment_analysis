# Error analysis: transformer_imdb

30 misclassified test examples, sampled at random.

| Cause | Count | What it means | Example |
|---|---|---|---|
| mixed | 9 | Positive and negative content in the same text | "Yep, Edward G. gives us a retro view of the criminal defense world. First he's an overzealous prosecutor who sends the wrong man to the chair (played passion..." (gold: negative; 'yawn' but also 'the hoot of the film') |
| missed_cue | 8 | A clear sentiment word or phrase is present, but the model missed or underweighted it | "<br /><br />..this movie being one of them.<br /><br />I remember, in the middle of the movie, me and my friend just<br /><br />looked at each other, shaked ..." (gold: negative; 'time to waste', 'catatonia') |
| truncated | 7 | The verdict comes after the 256 tokens DistilBERT reads | "The United States built the atomic bomb in order to show their superior military power and to end the Second World War. The movie Fat Man and Little Boy is a..." (gold: negative; criticism of the voice-over and effects comes after the cut) |
| no_signal | 3 | Nothing in the text reveals the label (neutral, or context is missing) | "I would love for members of the cast and crew to sit down and do an audio commentary on this movie! All of the different places that they went to film this m..." (gold: positive; a list of questions for the crew) |
| label_noise | 2 | The gold label looks wrong to a human reader | "Dare Rudd (John Wayne) and sidekick Dink Hooley (Syd Saylor) are itinerant cowpunchers who can't seem to stay in one place very long. In "Helltown", the boys..." (gold: negative; reads as a mild recommendation) |
| sarcasm | 1 | The literal words say the opposite of what is meant | "This movie, like so many others (Remember the Titans, Miracle), follows the basic sports-movie formula: There's a guy, he's a jerk. Jerk does bad. Jerk must ..." (gold: negative; mocks the genre, 'Weren't you touched?') |
