# Event Recommendation System

## Overview
This project implements a **content-based and behavior-enhanced event recommendation system** using Python, Pandas, and Scikit-learn. It predicts which upcoming events a user is most likely to engage with based on their **past interactions**, **user attributes**, and **event content**.

The system combines **text-based similarity**, **user–category affinity**, **event popularity**, and **contextual features** such as location and event timing. It produces **Top-K personalized recommendations** for each user.

## Why This Project
Real-world event platforms (like Eventbrite, Meetup, or Ticketmaster) need to suggest relevant events even when user history is sparse. This project demonstrates how to build such a system step-by-step — transforming raw CSV inputs into an ML-ready dataset, training a model, and generating recommendations.

The pipeline follows a **learning-to-rank (pointwise)** approach:
1. Build structured feature vectors for user–event pairs.
2. Train a logistic regression model to predict engagement likelihood.
3. Rank future events by predicted probability.

## Core Technologies
| Library | Purpose |
|----------|----------|
| **pandas** | Data manipulation and cleaning |
| **scikit-learn** | TF–IDF, logistic regression, cosine similarity |
| **scipy** | Sparse matrix operations |
| **numpy** | Numerical operations |
| **argparse** | Command-line interface |
| **dateutil** | Date parsing |

## Input Datasets
The recommender uses **three CSV files**:

### Users (`users.csv`)
| Column | Description |
|---------|--------------|
| `ID` | Unique user ID (integer) |
| `Name` | User name |
| `DOB` | Date of birth |
| `Gender` | M/F/Other |
| `City` | User’s city |
| `Country` | User’s country |
| `Interest` | Comma-separated list of user interests |

### Events (`events.csv`)
| Column | Description |
|---------|--------------|
| `ID` | Unique event ID (integer) |
| `Host User ID` | Creator of the event |
| `Category/Subcategory` | Event’s category (e.g., “Music / Jazz”) |
| `Description` | Text describing the event |
| `Price` | Event price |
| `Location` | City, Country |
| `Date/Time` | Start time of the event |

### Interactions (`interactions.csv`)
| Column | Description |
|---------|--------------|
| `UserID` | User who interacted |
| `Event ID` | Event they interacted with |
| `Interaction Type` | Type of engagement — `view`, `bookmark`, or `register` |
| `Location` | Where the interaction occurred |
| `Timestamp` | When the interaction happened |

## Feature Engineering
The **FeatureBuilder** class constructs numerical representations of users and events.

### 1. Text Features (TF–IDF)
- Combines `description`, `category`, `subcategory`, and `tags` into one text field.
- Uses `TfidfVectorizer` to extract important words and bigrams.
- Assigns higher weight to words unique to an event (IDF), e.g., “jazz festival” > “event”.

### 2. Category Encoding
- Uses `OneHotEncoder` to represent event categories as binary vectors.

### 3. Combined Representation
The final event matrix is created as:
```
event_text_matrix = hstack([X_text, X_cat])
```
which merges TF–IDF features and category encodings into a single sparse matrix.

## Behavioral Features

### User Profile Vector
Each user’s interest vector is computed as a weighted average of event vectors they’ve interacted with:
```
user_profile = weighted_sum(event_vectors * recency_decay)
```
Weights depend on:
- Interaction type (`view=0.2`, `bookmark=0.6`, `register=1.0`)
- Recency decay (recent events contribute more)

### Event Popularity
Each event gets a score based on frequency and recency of interactions.

### User–Category Affinity
Measures how strongly a user engages with certain categories:
```
affinity(u, c) = (clicks_uc + m * prior_c) / (total_u + m)
```

## Model Training
The model uses **logistic regression** to learn probabilities of engagement:
```
model = LogisticRegression(max_iter=1000)
model.fit(X, y)
```

Features include:
- `content_sim`, `same_city`, `same_country`, `imminence`
- `interest_overlap`, `popularity`, `user_cat_aff`

## Evaluation Metrics
- **AUC** — overall discrimination power
- **Recall@10** — fraction of relevant events in top-10 results
- **NDCG@10** — ranking quality based on position weighting

## Recommendation Generation
For a given user:
1. Select all **future events** not yet interacted with.
2. Compute features for each `(user, event)` pair.
3. Predict probabilities with the trained model.
4. Sort and display top-K recommendations.

## Command-Line Usage
Example:
```
python event-recomendator.py   --users_raw data/users.csv   --events_raw data/events.csv   --interactions_raw data/interactions.csv   --user_id 1   --k 10   --cutoff_days_ago 7
```

## Outputs
- **Offline metrics:** AUC, Recall@10, NDCG@10
- **Top-K recommendations:** Ranked list of likely future events for the user

## Design Philosophy
This system demonstrates how to bridge **content-based filtering** with **implicit behavioral modeling**:
- **Content-based:** via TF–IDF and cosine similarity.
- **Behavioral:** via user-category affinity and popularity.
- **Temporal awareness:** via recency and imminence features.

## Future Improvements
- Replace TF–IDF with **Transformer embeddings** (e.g., Sentence-BERT).
- Add **pairwise/listwise ranking** models (RankNet, LambdaMART).
- Introduce **collaborative filtering** for user-user similarity.
- Serve as a REST API with **FastAPI**.
- Add continuous learning and online retraining.

