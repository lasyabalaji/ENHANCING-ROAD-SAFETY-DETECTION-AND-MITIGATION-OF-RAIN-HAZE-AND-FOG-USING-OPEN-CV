import os
import traceback
import uuid

from django.conf import settings
from django.shortcuts import render

from rhfd.models import ImageModel
from rhfd.forms import ImageForm
from rhfd.haze_removal import enhance


def predict(request):
    if request.method != "POST":
        return render(request, 'index.html')

    imageForm = ImageForm(request.POST, request.FILES)
    if not imageForm.is_valid():
        return render(request, 'index.html', {"message": "Please choose a valid image file."})

    imageModel = ImageModel()
    imageModel.photo = imageForm.cleaned_data["photo"]
    imageModel.save()

    # Each request writes to its own folder so users don't overwrite each
    # other's results and the browser never shows a cached old image.
    result_id = uuid.uuid4().hex
    out_dir = os.path.join(settings.MEDIA_ROOT, "results", result_id)

    try:
        enhance(imageModel.photo.path, out_dir)
    except Exception:
        traceback.print_exc()
        return render(request, 'index.html', {"message": "Processing failed. Please try another image."})

    result_url = settings.MEDIA_URL + "results/" + result_id + "/"
    return render(request, 'result.html', {"result_url": result_url})
