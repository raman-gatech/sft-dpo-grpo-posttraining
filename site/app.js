(() => {
  const dialog = document.getElementById("figure-lightbox");
  const img = document.getElementById("lightbox-img");
  const title = document.getElementById("lightbox-title");

  if (!dialog || !img || !title) return;

  document.querySelectorAll(".figure-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      img.src = btn.dataset.src || "";
      img.alt = btn.dataset.alt || "";
      title.textContent = btn.dataset.title || "Figure";
      dialog.showModal();
    });
  });

  // Fallback for browsers without native <dialog closedby="any"> support (e.g. Safari)
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        rect.top <= event.clientY &&
        event.clientY <= rect.top + rect.height &&
        rect.left <= event.clientX &&
        event.clientX <= rect.left + rect.width;
      if (!inside) {
        dialog.close();
      }
    });
  }
})();
