## **Theory**

![pasted image 20260718195557](attachments/pasted-image-20260718195557.jpg)

1. ==Documents==  
   - Individual units of data that you're searching over. 
   - It's like any JSON Object. 
   - Ex: Books in the bookstore
   
   ```
	{
	  "id": "XYZ123",
	  "title": "The Great Gatsby",
	  "author": "F. Scott Fitzgerald",
	  "price": 10.99,
	  "createdAt": "2024-01-01T00:00:00.000Z"
	  }
   ```

2. ==Indices== 
   - Index is collection of documents. Each document is associated with unique ID and set of fields, which are key-value pairs that contain the data you're searching over. 
   - Think of index as DB table
   - Searches happen against these indices and returns document results which match the search criteria
   - We'll create an index for our books, but we might have indexes for any number of different entities relevant to our business. Reviews, users, orders, etc.

3. ==Mappings and Fields==
   - Mapping: Schema of the index. 
     - It defines the fields that the index will have, datatype of each field, and other properties like how field is processed and indexed.
     - You can put whatever data you want in the document, but mapping determines which fields are searchable and what type of data they contain
     - Can be arbitrarily complex. Eg: can nest objects and arrays within docs, use geospatial types like geo_point and geo_shape, define custom analyzers, or even use embeddings for semantic search
     - Here's an example of a mapping:
     
       ```
       {
		  "properties": {
		    "id": { "type": "keyword" },
		    "title": { "type": "text" },
		    "author": { "type": "text" },
		    "price": { "type": "float" },
		    "createdAt": { "type": "date" }
		  }
		}
       ```

	- Crucial because it tells ES how to interpret the data you're storing.
	- Eg: Mapping is ES’s instruction sheet for each field. It tells Elasticsearch whether a value should be treated as one exact label or broken into searchable words. An id like XYZ123 is a keyword because you usually want an exact match. Elasticsearch keeps the whole value together, like a dictionary key. A title is text because you may search for one word inside it. For The Great Gatsby, Elasticsearch can store links like great → this book and gatsby → this book, which makes word searches fast. (The key difference is what kind of search you need. An id is usually an exact label, so Elasticsearch stores XYZ123 as one complete value. Searching for XYZ123 finds that one book, much like looking up a key in a dictionary. A title needs word search. For The Great Gatsby, Elasticsearch breaks the title into words such as the, great, and gatsby. It then keeps a lookup list like gatsby → books containing “gatsby.” So a search for great can find the book even though you did not type the full title. Use keyword when the full value must match exactly. Use text when users should be able to search for words inside the value.)
	- Mapping also have some important implications on performance of your cluster: If you include a lot of fields in your mapping that aren't actually used in search, this increases the memory overhead of each index. This can lead to performance issues and increased costs. Say you have a **User** object with 10 fields, but you only allow searching by 2 of them. if you map the entire object, you're wasting memory on the 8 fields that you're not using. This is notable because a lot of control that you will exert over query performance depends on adjustments to the mapping and various cluster parameters. 


# Basic Use

- Walk through of a series of operations to create an index, store some data, and perform a search to get an idea of the essential functionality:

### ==Create an Index==
- simple PUT request will create an index with dynamic mapping, 1 shard, and 1 replica,(params can be updated after index is created)
- ```
  // PUT /books
	{
	  "settings": {
	    "number_of_shards": 1,
	    "number_of_replicas": 1
	  }
	}
  ```

### ==Set a Mapping==


# References:

1. https://www.hellointerview.com/learn/system-design/deep-dives/elasticsearch
2. https://www.youtube.com/watch?v=PuZvF2EyfBM