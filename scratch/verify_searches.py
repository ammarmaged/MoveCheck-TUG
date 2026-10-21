with open('scratch/live_doc.txt', 'r', encoding='utf-8', errors='ignore') as f:
    text = f.read()

searches = [
    ("Search 1 (Req 4 STS)", "If the mid-hip coordinate fails to reach the calibrated upright standing height threshold"),
    ("Search 2 (Req 5 Cadence)", "Turning & Gait Spatiotemporal Parameters: Counts during the 180"),
    ("Search 3 (Req 5 STS angles)", "Transfer Kinematics & Postural Angles: counts the number of incomplete rising/rocking attempts"),
    ("Search 4 (Req 6 Tier 1)", "Tier 1: Real-Time Annotated Video Overlay (Visual Verification):"),
    ("Search 5 (Req 6 Tier 2)", "Turn step count (N_turn), (steps/min)."),
    ("Search 6 (State 1 thresholds)", "Exits to Walk-Out when pelvis altitude reaches >= 85% of standing height and vertical velocity reaches its zero-crossing"),
    ("Search 7 (State 4 Gate 2)", "State 4: Walk-In (Sustained Return Translation, Chair Approach Completion Zone")
]

for name, s in searches:
    count = text.count(s)
    print(f'{name}: count = {count}')
