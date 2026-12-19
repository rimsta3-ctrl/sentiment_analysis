# Error analysis: baseline_twitter

30 misclassified test examples, sampled at random.

| Cause | Count | What it means | Example |
|---|---|---|---|
| no_signal | 14 | Nothing in the text reveals the label (neutral, or context is missing) | "@user Ryan are you going to the EM-CON I swore I saw something with you on it saying for next year? sorry if im wrong!" (gold: positive) |
| missed_cue | 6 | A clear sentiment word or phrase is present, but the model missed or underweighted it | "sunggyu at the back i wonder if he's okay https://t.co/MwLo6RSyHW" (gold: negative) |
| label_noise | 3 | The gold label looks wrong to a human reader | "i don't know how you feel about me which means means i don't know how to act around you" (gold: positive) |
| sarcasm | 3 | The literal words say the opposite of what is meant | "@user welcome to my version of twitter hell @user" (gold: negative) |
| negation | 2 | Polarity is flipped by a negation (not, can't, never) | "What's the best part about signing Benteke? That he won't play for United or chelsea" (gold: positive) |
| mixed | 1 | Positive and negative content in the same text | "I read David's tweet thinking "damn only one month of summer left? That sucks" but then I realized I start college August 24th too" (gold: positive) |
| language | 1 | Not (mainly) English | "@user la class's" (gold: positive) |
