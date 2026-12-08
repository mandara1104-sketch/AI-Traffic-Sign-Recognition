
// Get HTML elements
const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const result = document.getElementById("result");
const predictButton = document.getElementById("predictButton");

// Initially hide image preview
preview.style.display = "none";

// Display selected image
imageInput.addEventListener("change", function () {

    const file = imageInput.files[0];

    if (!file) {
        preview.style.display = "none";
        preview.removeAttribute("src");
        result.textContent = "Your prediction will appear here.";
        return;
    }

    // Check image format
    if (!file.type.startsWith("image/")) {
        alert("Please select a valid image.");
        imageInput.value = "";
        preview.style.display = "none";
        return;
    }

    // Display image preview
    const reader = new FileReader();

    reader.onload = function (event) {
        preview.src = event.target.result;
        preview.style.display = "block";

        result.textContent =
            "Image uploaded successfully! Click Recognize Traffic Sign.";
    };

    reader.onerror = function () {
        result.textContent = "Unable to read the selected image.";
    };

    reader.readAsDataURL(file);
});

// Send image to AI model
predictButton.addEventListener("click", async function () {

    const file = imageInput.files[0];

    if (!file) {
        alert("Please upload a traffic sign image first!");
        return;
    }

    // Prepare image for Flask backend
    const formData = new FormData();
    formData.append("image", file);

    try {

        predictButton.disabled = true;
        predictButton.textContent = "Recognizing...";
        result.textContent = "AI is analyzing your traffic sign...";

        // Connect to Flask prediction API
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        // Display prediction
        result.innerHTML = `
            <strong>Prediction Successful!</strong><br><br>
            Traffic Sign Class: ${data.class_name}<br>
            Class ID: ${data.class_id}<br>
            Confidence: ${data.confidence}%
        `;

    } catch (error) {

        result.textContent = "Error: " + error.message;

    } finally {

        predictButton.disabled = false;
        predictButton.textContent = "Recognize Traffic Sign";

    }

});
