document.getElementById('detectBtn').addEventListener('click', async () => {
    const reviewText = document.getElementById('reviewInput').value;
    const resultDiv = document.getElementById('result');
    const predictionSpan = document.getElementById('predictionResult');

    if (!reviewText.trim()) {
        alert("Please enter a review.");
        return;
    }

    resultDiv.classList.add('hidden');
    predictionSpan.textContent = "Analyzing...";
    resultDiv.classList.remove('hidden', 'fake', 'genuine');

    try {
        const response = await fetch('http://127.0.0.1:5000/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ review: reviewText })
        });

        const data = await response.json();

        if (data.prediction === "Fake") {
            predictionSpan.textContent = "This appears to be a Fake Review.";
            resultDiv.classList.add('fake');
        } else {
            predictionSpan.textContent = "This appears to be a Genuine Review.";
            resultDiv.classList.add('genuine');
        }

        resultDiv.classList.remove('hidden');

    } catch (error) {
        console.error('Error:', error);
        predictionSpan.textContent = "An error occurred. Make sure the backend is running.";
        resultDiv.classList.remove('hidden');
    }
});
