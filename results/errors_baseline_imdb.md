# Error analysis: baseline_imdb

30 misclassified test examples, sampled at random.

| Cause | Count | What it means | Example |
|---|---|---|---|
| mixed | 15 | Positive and negative content in the same text | "I was given a DVD of Public Enemies and was expecting it to be the 2009 version but it wasn't - it was this! Sure, it wasn't the greatest movie I have ever s..." (gold: positive; 'wasn't the greatest' but worth more than its rating) |
| missed_cue | 11 | A clear sentiment word or phrase is present, but the model missed or underweighted it | "This is a pretty interesting experiment to watch. It's the first ever, still existing attempt, to unite sight with sound. It features two men dancing to a vi..." (gold: positive; 'very interesting to watch', 8/10) |
| no_signal | 2 | Nothing in the text reveals the label (neutral, or context is missing) | "Goof: Factual error<br /><br />When Charlie walks out of the room to commit suicide he takes his gun with a silencer. After a few seconds we hear a loud bang..." (gold: positive; a goof report) |
| sarcasm | 1 | The literal words say the opposite of what is meant | "From time to time it's very advisable for the aristocracy to watch some silent film about the harsh life of the common people in order to remind themselves o..." (gold: negative; ironic aristocrat persona) |
| label_noise | 1 | The gold label looks wrong to a human reader | "Not as bad as some people say...This is a unofficial Bond movie and a remake of "Thunderball", written by Kevin McClory (co- producer in "Thunderball"). Well..." (gold: negative; reads as positive, labelled negative) |
