const fileInput = document.getElementById("file-input");
const chooseButton = document.getElementById("choose-button");
const imageBox = document.getElementById("image-box");
const imageNameDisplay = document.getElementById("image-name-display");
const imageNameLabel = document.getElementById("image-name-label");

const userNameInput = document.getElementById("user-name-input");

const resultHeading = document.getElementById("result-heading");
const resultTrue = document.getElementById("result-true");
const resultFalse = document.getElementById("result-false");

const retryButton = document.getElementById("retry-button");

const resultBox = document.getElementById("result-box");
const formBox = document.getElementById("form-box");


imageNameLabel.hidden = true;

resultFalse.hidden = true;
resultTrue.hidden = true;

resultBox.hidden = true;

chooseButton.addEventListener('click', () => {
    console.log('chooseButton clicked');
    fileInput.click();
})

fileInput.addEventListener("change", () => {
    const file = event.target.files[0];
    displayImageName(file.name)
    handleImage(file)
})

imageBox.addEventListener("dragover", () => {
    event.preventDefault();
})

imageBox.addEventListener("drop", () => {
    event.preventDefault();
    file = event.dataTransfer.files[0];
    displayImageName(file.name)
    handleImage(file)
})

retryButton.addEventListener('click', () => {
    console.log("asd")
    //window.location.reload()
})

function displayImageName(name) {
    imageNameLabel.hidden = false;
    imageNameDisplay.innerText = name;
}

async function handleImage(file) {
    console.log(file.type)
    if (file.type.startsWith('image') == true) {
        
        console.log("Image is valid!")


        // turn the image into base64

        const buffer = await file.arrayBuffer();
        const bytes = new Uint8Array(buffer);
        let binary = "";
        bytes.forEach(byte => binary += String.fromCharCode(byte));

        const base64 = btoa(binary);
        
        
        // ask the backend whether there is a hedgehog or not
        const response = await fetch("https://hedgehog.wirkaufenralfschuhmacher.de/api/isitahedgehog", {
            method: "POST",
            headers: { "Content-Type": "application/json"},
            body: JSON.stringify({ 'name': userNameInput.value, 'img': base64}),
        });

        const result = await response.json();
        console.log(result);

        formBox.hidden = true;
        resultBox.hidden = false;
        if (result == "yes") {
        resultTrue.hidden = false;
        } else {
        resultFalse.hidden = false;
        };

    }
    else {
        alert("Please choose a valid image!");
    };
};