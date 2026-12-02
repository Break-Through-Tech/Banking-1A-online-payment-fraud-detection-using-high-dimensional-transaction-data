# Banking 1A Demo Transcript

This walkthrough uses example payments in the public and local demos. The policy comparison uses archived IEEE-CIS blind-test results. The narration uses a [Kokoro synthetic voice](https://github.com/thewh1teagle/kokoro-onnx).

## Which payment would you check first?

Say you're reviewing payments and you've only got time to check one. If you sort by how likely a payment is to be fraud, this smaller payment comes up first.

## Change the ranking and the queue changes

Now watch what happens when I switch to expected loss. A bigger payment moves to the top. It looks less suspicious, but if it's fraud, there's more money at stake.

## Same number of reviews, more fraud dollars found

Would that actually help? We tried both ways on a later month of payments. With the same number of reviews, expected loss found more fraud dollars. The trade-off? More of those reviews turned out to be legitimate payments.

## A fixed cutoff can send more work to the team

There's a staffing catch, too. If I use a fixed cutoff, a busy stretch can send more payments to the team than it has time to review.

## See why a payment was flagged

Here's what it looks like in the local app. I'll score a made-up payment using the model we trained. It gets flagged, and underneath the score you can see what pushed the model toward that decision.

## Send the sorted queue to an analyst

When I'm done, I can export the queue in the order I'd review it. That's what we built: a way to decide where to spend the next review.
