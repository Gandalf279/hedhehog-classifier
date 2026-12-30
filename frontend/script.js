const fileInput = document.getElementById("file-input");
const chooseButton = document.getElementById("choose-button");
const imageBox = document.getElementById("image-box");
const imageNameDisplay = document.getElementById("image-name-display");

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


function displayImageName(name) {
    imageNameDisplay.innerText = name;
}

function handleImage(file) {
    console.log(file.type)
    if (file.type.startsWith('image') == true) {
        console.log("Image is valid!")
    }
    else {
        alert("Please choose a valid image!")
    }
}