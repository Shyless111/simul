mt5_path = "./pretrained_weight/mt5-base"

# label paths
train_label_paths = {
                    "CSL_News": "./data/CSL_News/CSL_News_Labels.json",
                    "CSL_Daily": "./data/CSL_Daily/labels.train",
                    "WLASL": "./data/WLASL/labels-2000.train",
                    "How2Sign": "./data/How2Sign/labels.train",
                    "PHOENIX14T": "./dataset/PHOENIX14T/labels.train",
                    "OpenASL": "./data/OpenASL/labels.train",
                    }

dev_label_paths = {
                    "CSL_News": "./data/CSL_News/CSL_News_Labels.json",
                    "CSL_Daily": "./data/CSL_Daily/labels.dev",
                    "WLASL": "./data/WLASL/labels-2000.dev",
                    "How2Sign": "",
                    "PHOENIX14T": "",
                    "OpenASL": "./data/OpenASL/labels.dev",
                    }

test_label_paths = {
                    "CSL_News": "./data/CSL_News/CSL_News_Labels.json",
                    "CSL_Daily": "./data/CSL_Daily/labels.test",
                    "WLASL": "./data/WLASL/labels-2000.test",
                    "How2Sign": "./data/How2Sign/labels.test",
                    "PHOENIX14T": "./dataset/PHOENIX14T/labels.test",
                    "OpenASL": "./data/OpenASL/labels.test",
}


# video paths
rgb_dirs = {
            "CSL_News": './dataset/CSL_News/rgb_format',
            "CSL_Daily": './dataset/CSL_Daily/sentence-crop',
            "WLASL": "./dataset/WLASL/rgb_format",
            "How2Sign": "./dataset/How2Sign/rgb_format",
            "PHOENIX14T": "./dataset/PHOENIX14T/PHOENIX-2014-T-release-v3/PHOENIX-2014-T/features/fullFrame-210x260px",
            "OpenASL": "./dataset/OpenASL/rgb_format",
            }

# pose paths
pose_dirs = {
            "CSL_News": './dataset/CSL_News/pose_format',
            "CSL_Daily": './dataset/CSL_Daily/pose_format',
            "WLASL": "./dataset/WLASL/pose_format",
            "How2Sign": "./dataset/How2Sign/pose_prepared_20261103/extracted/{}-pose-rtmpose-192",
            "PHOENIX14T": "./dataset/PHOENIX14T/pose/{}",
            "OpenASL": "./dataset/WLASL/pose_format",
}
