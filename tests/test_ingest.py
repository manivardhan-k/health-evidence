from evidence_agent.ingest import is_retracted, parse_pubmed_xml


def test_pubmed_uses_the_articles_own_ids_and_mesh_headings():
    xml = b"""<PubmedArticleSet><PubmedArticle>
      <MedlineCitation><PMID>15</PMID><MeshHeadingList>
        <MeshHeading><DescriptorName>Humans</DescriptorName></MeshHeading>
        <MeshHeading><DescriptorName>Adult</DescriptorName></MeshHeading>
      </MeshHeadingList></MedlineCitation>
      <PubmedData><ArticleIdList><ArticleId IdType="pmc">PMC15</ArticleId></ArticleIdList>
        <ReferenceList><Reference><ArticleIdList><ArticleId IdType="doi">10.1/other</ArticleId>
        </ArticleIdList></Reference></ReferenceList>
      </PubmedData></PubmedArticle></PubmedArticleSet>"""
    record, = parse_pubmed_xml(xml)
    assert record["mesh_terms"] == ["Humans", "Adult"]
    assert record["pmcid"] == "PMC15"
    assert record["doi"] is None


def test_linked_retraction_marks_only_the_withdrawn_article():
    xml = b"""<PubmedArticleSet><PubmedArticle>
      <MedlineCitation><PMID>15</PMID><CommentsCorrectionsList>
        <CommentsCorrections RefType="RetractionIn"><PMID>16</PMID></CommentsCorrections>
      </CommentsCorrectionsList></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    assert is_retracted(parse_pubmed_xml(xml)[0])
    assert not is_retracted(parse_pubmed_xml(xml.replace(b"RetractionIn", b"ErratumIn"))[0])


def test_only_the_articles_own_trial_group_is_kept():
    xml = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation>
      <PMID>32</PMID><Article><AuthorList><Author>
        <CollectiveName>MOON Study Team</CollectiveName>
      </Author></AuthorList></Article></MedlineCitation>
      <PubmedData><ReferenceList><Reference><CollectiveName>STAR Group</CollectiveName>
      </Reference></ReferenceList></PubmedData></PubmedArticle></PubmedArticleSet>"""
    assert parse_pubmed_xml(xml)[0]["collective_authors"] == ["MOON Study Team"]
