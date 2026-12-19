DATA_URL = https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip

.PHONY: data clean-data

data:
	mkdir -p data
	wget -c $(DATA_URL) -O data/cell_images.zip
	unzip -q -o data/cell_images.zip -d data/
	find data -name "Thumbs.db" -delete

clean-data:
	rm -rf data/