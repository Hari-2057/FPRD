import pandas as pd
import requests
import os
import ssl

# URL for the Ott et al. deceptive opinion spam dataset
DATA_URL = "https://raw.githubusercontent.com/swcwang/deceptive_hotel_review/master/deceptive-opinion.csv"
DATA_FILE = "data/hotel_reviews.csv"

def download_dataset():
    print(f"Attempting to download dataset from {DATA_URL}...")
    try:
        # Bypass SSL verification if needed (common in some environments)
        response = requests.get(DATA_URL, verify=False)
        if response.status_code == 200:
            with open(DATA_FILE, "wb") as f:
                f.write(response.content)
            print("Dataset downloaded successfully.")
            
            # Verify the dataset has enough data
            try:
                df = pd.read_csv(DATA_FILE)
                if len(df) < 20: 
                    print("Downloaded dataset seems too small. Switching to synthetic.")
                    create_synthetic_dataset()
                else:
                    print(f"Dataset valid with {len(df)} records.")
            except Exception:
                print("Downloaded file is corrupt. Switching to synthetic.")
                create_synthetic_dataset()
        else:
            print(f"Failed to download dataset. Status code: {response.status_code}")
            create_synthetic_dataset()
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        create_synthetic_dataset()

def create_synthetic_dataset():
    print("Creating ENHANCED synthetic dataset for testing...")
    # diverse mix of generated reviews
    data = {
        "text": [
            # Truthful Positive
            "The hotel was amazing! Great service and clean rooms.",
            "Best vacation ever! Loved the pool and the food.",
            "Comfortable bed and friendly staff.",
            "Highly recommend this place! Beautiful view.",
            "Efficient check-in and spacious room. Will return.",
            "Breakfast was delicious with many options. Staff was polite.",
            "Location is perfect, right in the city center.",
            "Clean, quiet, and comfortable. Exactly what I needed.",
            "The concierge was very helpful with directions.",
            "Great value for the price. Cleanliness was top notch.",
            
            # Truthful Negative
            "Horrible experience. Rude staff and dirty sheets.",
            "Average stay. Not bad but not great either.",
            "Disgusting food and noisy neighbors.",
            "The AC was broken and the room was hot.",
            "Wait time for check-in was over an hour.",
            "Bathroom was tiny and had a weird smell.",
            "Overpriced for what you get. Wifi didn't work.",
            "Carpet was stained and looked old.",
            "Housekeeping didn't clean the room for two days.",
            "Loud construction noise started at 6 AM.",

            # Deceptive Positive (Fake) (Often overly enthusiastic, vague, uses "we", "us", excessive adjectives)
            "My husband and I stayed at the hotel and we loved every minute of it!",
            "This is the best hotel in Chicago without a doubt.",
            "Luxurious accommodations and superior service.",
            "A truly magnificent experience from start to finish.",
            "The ambiance was breathtaking and the staff treated us like royalty.",
            "Unparalleled luxury and comfort. Highly recommended.",
            "We had a wonderful time! The staff went above and beyond.",
            "Simply the best hotel experience of my life.",
            "Everything was perfect and pristine. 5 stars!",
            "I can't wait to go back. It was like a dream come true.",

            # Deceptive Negative (Fake) (Often vague, extreme, attacks competitors)
            "Worst hotel in the city. Avoid at all costs.",
            "Terrible. Found bugs in the bed.",
            "Do not stay here. It is a scam.",
            "Complete disaster. Nothing like the photos.",
            "Rude management and filthy rooms.",
            "I will never stay here again. Absolute nightmare.",
            "They overcharged my credit card and refused to refund.",
            "The staff stole money from my room.",
            "Bed bugs everywhere! Health hazard.",
            "Avoid this place if you value your sanity."
        ],
        "deceptive": [
            "truthful", "truthful", "truthful", "truthful", "truthful", "truthful", "truthful", "truthful", "truthful", "truthful",
            "truthful", "truthful", "truthful", "truthful", "truthful", "truthful", "truthful", "truthful", "truthful", "truthful",
            "deceptive", "deceptive", "deceptive", "deceptive", "deceptive", "deceptive", "deceptive", "deceptive", "deceptive", "deceptive",
            "deceptive", "deceptive", "deceptive", "deceptive", "deceptive", "deceptive", "deceptive", "deceptive", "deceptive", "deceptive"
        ]
    }
    df = pd.DataFrame(data)
    df.to_csv(DATA_FILE, index=False)
    print("Enhanced synthetic dataset created with 40 samples.")

if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
    download_dataset()
