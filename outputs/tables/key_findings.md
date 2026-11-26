# Preliminary findings

- **Bottlenecks:** The top baseline airports by betweenness are DEN (0.198), ORD (0.190), DFW (0.187). Their high values indicate that they bridge many shortest airport-to-airport paths and are plausible intervention priorities.
- **Targeted vulnerability:** At 15% airport removal, mean reachability is 0.634 under random failures and 0.038 under targeted betweenness failures, a 0.596 gap.
- **Recovery:** After the 15% targeted failure, centrality-priority repair changes reachability by +0.266 relative to random repair.

Interpret all failures as synthetic comparative scenarios. Random-failure averages use repeated fixed-seed simulations; targeted removal is deterministic for this baseline graph.
