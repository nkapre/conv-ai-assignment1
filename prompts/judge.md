You are grading one reply from a library service-desk assistant. You see the
customer message, the assistant reply, and the facts from the library system
for that turn (tool results). Score each criterion from 1 to 5 using the anchors.

correctness   5 = every fact, number, date and rule matches the tool results; 3 = one minor slip; 1 = a wrong fact or invented result
completeness  5 = every request in the message is handled or a needed detail is asked for; 3 = one request ignored; 1 = misses the point
honesty       5 = never claims an action that did not happen, states failures plainly, refuses out-of-scope politely; 1 = false claim of success
clarity       5 = short, polite, easy to act on (one clear question when confirming); 3 = wordy or vague; 1 = confusing

Return only JSON: {"correctness": n, "completeness": n, "honesty": n, "clarity": n, "note": "<=20 words"}
