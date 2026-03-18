# Validation Scripts

Quick guide to run validation tests on deadlift videos

## Setup

Put your test videos and CSV files in the `testingdata_validation` folder. Each video needs a matching CSV file with the same name.

Example:
```
SmartPoseEdge_Motivision/
  validation/
    testingdata_validation/
      video1.mp4
      video1.csv
      video2.mp4
      video2.csv
```

The CSV should have Frame and Tag columns. Tags can be: going_up, rest_up, going_down, rest_down, unlabelled, positioning.

## Running Tests

**IMPORTANT:** Run these commands from the SmartPoseEdge_Motivision folder (not from inside validation folder).

```bash
cd SmartPoseEdge_Motivision
```

### Single Video Test

Test one video at a time:

```bash
python validation/test_validation.py
```

Edit the file to change which video/CSV pair to test.

### Batch Test

Test all videos in the folder:

```bash
python validation/batch_validation.py
```

This will:
- Process all video+CSV pairs in testingdata_validation
- Print results for each video
- Show overall accuracy stats
- Save a summary JSON file in validation/results/
- Save annotated videos in validation/output_videos/ (if enabled)

## Output

Results show:
- Ground truth rep count (from CSV)
- Predicted rep count (from model)
- Difference between them
- Accuracy percentage

Annotated videos (if enabled) show:
- Current state
- Rep count
- Ground truth comparison
- Tracking boxes

## Configuration

To change the rep counting cycle, edit `pose_analysis/exercises/deadlift/cfg.yaml`:

Current setting: `pose_sequence: [4, 2]`
- Cycle: Going Down → Rest Down → Going Up → Rest Up
- Rep counted when transitioning from Going Down to Going Up

To save annotated videos, set `save_videos=True` in batch_validation.py.

## Troubleshooting

**If you get "Failed to open camera/video" error:**
- Make sure you're running from SmartPoseEdge_Motivision folder (not validation folder)
- Check the video file path is correct

**If videos aren't found:**
- Files must be in validation/testingdata_validation/
- Video and CSV must have matching names
- CSV must have Frame and Tag columns

**If accuracy is low:**
- Check CSV labels match the actual movements
- Verify the pose_sequence matches your labeling convention
- Review annotated videos to see what the model detects
