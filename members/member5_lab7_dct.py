import scipy.fftpack


def dct_2d(arr):
  dct = scipy.fftpack.dct(arr, axis=0 , norm='ortho')
  return scipy.fftpack.dct(dct, axis=1 , norm = 'ortho')


def idct_2d(arr):
  idct =scipy.fftpack.idct(arr, axis=0 , norm='ortho')
  return scipy.fftpack.idct(idct, axis=1 , norm = 'ortho')
