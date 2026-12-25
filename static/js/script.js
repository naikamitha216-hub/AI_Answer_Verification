document.addEventListener("DOMContentLoaded", () => {

    // Step 1: Find the evaluation upload form
    const form = document.querySelector(
        'form[data-confirm-evaluation]'
    );

    // Step 2: Check whether the form exists
    if (form) {

        // Step 3: Display a confirmation before submission
        form.addEventListener("submit", (event) => {

            const confirmed = window.confirm(
                "Upload these files and start evaluation?"
            );

            // Step 4: Stop submission if the user cancels
            if (!confirmed) {
                event.preventDefault();
            }
        });
    }
});